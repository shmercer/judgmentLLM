# JudgmentLLM study qualification

**Version 1.0.0 · 2026-12-04.** This specification defines study readiness for
JudgmentLLM and the installed `rubricLLM` interface. The
[M5-S / M6A handoff](rubricllm-study-handoff.md) tracks implementation and the
[implementation plan](implementation-plan.md) retains the broader parity and
release work. Qualification uses synthetic inputs and existing approved
live-testing authority. Additional billable work requires separate authorization.
Production student writing stays out of qualification.

## Reference materials and provenance

Reuse the [Issue #39 package](../examples/study-native/README.md) as the
authoritative record of rubric content and prompt design. Preserve the original
12 traits in order, their ordered string category labels `"0"`, `"1"`, and
`"2"` with separate numeric codes `0`, `1`, and `2`, all score-1 OR
alternatives, the role and context for the intended learners, the archived
15-minute Internet/travel writing task, and the one-sentence explanation
instruction. Use the committed synthetic essay fixture for previews and pilot
coverage. Use the archived native previews to check that the native projection
preserves the assessment content and the expected output fields. Preserve both
the original and native prompt/schema commitments. Record any study-specific
transport or rendering changes as new evidence with their own commitments.
[Original Issue #39](https://github.com/shmercer/judgmentllm/issues/39)

### Verified committed bytes

The inspected snapshot is JudgmentLLM commit
`80c89603884483b10935047c26aec6d685d1c01c`, with Git tree
`8ea04cc8b7b32f2fddaec925a48ab26a88c9ceed` at `examples/study-native`. All 749
package files matched the checkout. The committed manifests and support archive
account for 350 rubric and 332 comparative-judgment (CJ) entries, including 156
prompt/schema pairs in each set. All 312 pairs match the original preview
archive byte for byte. The 390 native previews match the request plan and each
record's prompt, canonical schema, provider projection and payload hashes.
The decoded native JSONL SHA-256 is
`e55387c30dc8643381b3d2e3d1ee4ffc8abb772c1bc5df3d582c0523bf82cbc5`,
as recorded in the plan. The separate 650-preview archive is earlier draft
evidence with different synthetic essays. All paths in the table are relative
to `examples/study-native/`. The pinned manifests provide the per-file hashes
for the remaining source configs and rendered samples.
[Committed package snapshot](https://github.com/shmercer/judgmentllm/tree/80c89603884483b10935047c26aec6d685d1c01c/examples/study-native)

| Committed file | SHA-256 |
| --- | --- |
| `sources/rubric/rubric_12_traits.yaml` | `ba14a2fbdf515fbba806ed484cbb0c7295f93cc656da3c78706b023ccc4b4d63` |
| `sources/rubric/original_rubric_source.txt` | `141b0f40cbe1182c97fc0cb38411b3de0613c5b1a4b368237eff92a5748ec4eb` |
| `sources/rubric/writing_task.txt` | `17f3a63d3892dcb9ed3c4dcbfee6426eca58f31c5b627d08d4c9326e12c30d10` |
| `sources/rubric/responses_demo.csv` | `cac5194f4e5d0c7bce83c920e04561d500ccc84a985b05ff5330a790d692e038` |
| `sources/rubric/prompts/all_12_score_only.txt` | `df96a8dba0dd6f365451b68b5b41badab33ef78a709ab7a84f8f2daa6c85f3cc` |
| `sources/rubric/prompts/all_12_score_explanation.txt` | `4b2a0ef9decb04e2e90ef3a9d4282ce25f81fdf4c42fffb3fcdcbcdd3dcced77` |
| `sources/rubric/prompts/one_trait_score_only.txt` | `ac1499b2b47ad2aaf635078d68b763546ec10ef5f96cab6b5a5837f97e24ab61` |
| `sources/rubric/prompts/one_trait_score_explanation.txt` | `00242d7b8388928a0f7b7f8da9ca3c4e16ebcb68fa95146ff4639d41d34a8fcc` |
| `sources/rubric/manifest_sha256.json` | `ed4236eae36a004985748780d95dd5cd2edb43d5d27e3e2db7f801e5d74028b9` |
| `sources/cj/manifest_sha256.json` | `22b5340dbbd613fb26cb57737e2f7dce45d9f63c46958cdf9099ee07a806c2e0` |
| `original-manifests.json` | `fc289257f1b76fb1afaeb6b10c9f5be63d5d17728e972164082b5cb2b1c269a6` |
| `original-support-files.jsonl.gz.base64` | `652f01ffb7d73306aa3e2d3ee69e7a22bffe6bb3496e7ad48334b1b889ff45e5` |
| `original-previews.jsonl.gz.base64` | `3cde702092b336f73797e7e91e41adef333fad9965b022e334f5e35077d0ecb4` |
| `native-previews.jsonl.gz.base64` | `5aacf3d936f7675e27bea5f0ddfacaba7eab509860c2ed1e4c38f282e51eace8` |
| `request-plan.json` | `82aa5dc4f0de5417b2b44404e5a4db8cc4c721f5263ccb283472002c3a7e1f0d` |
| `expected-previews.jsonl.gz.base64` | `bfe4e4bfa4ba5204345b5c77b006054aa61ffa90382c46dcb4b57632c247fb9b` |
| `source-verification.json` | `8d3787c9219a1d1ee189e3c88ed03a2ce72a30cce5aeabc4328a230a3ab051b9` |

The direct-scoring fixture contains one synthetic essay, `essay_demo_001`.
The committed [renderer review](../examples/study-native/sources/rubric/renderer_review.json)
records the earlier v2 source as `ed8fe3667dbb21d12123e5073f825ef68e66abd5`
and the v3 text-mode sample renderer as
`528b82088831b3280c02a1154a1a704a11a70f5a` (RunSpec 3, presentation
revision 2). The [import verification receipt](../examples/study-native/source-verification.json)
records the independent original-package comparison at
`cebbf1504010f7c9f1d154e2705315523d717f97`. These earlier commits are
attributed to their receipts. This check read the pinned committed package
and compared existing bytes, without re-rendering or reopening private originals.

### Earlier qualification evidence

The public exploratory report records source commitment
`07a6d73410395ebe21bc67bc5194e14ca5917c0c` and **48 successful API responses**
(42 native pilot cases and six explicit-effort probes). The public offline
follow-up reports 48 SDK-response replays and **246 normalized results**,
including **228 rubric** and 18 CJ results, with JSONL/CSV and R checks.
These counts come from the public reports. The exploratory requests used raw
HTTP. The original outbound request bytes and full transport evidence were
incomplete, and the replay reports were reviewed without rerunning the private
work. Retain the recorded Flex failures and separately served Standard
successes in their original scope. The public evidence supports scoped
response-shape, explicit-effort and offline processing checks. Native Batch
and its native schema enforcement still require exact-mode evidence.
[Exploratory live report](https://github.com/shmercer/judgmentllm/issues/39#issuecomment-6871173783) ·
[Offline replay report](https://github.com/shmercer/judgmentllm/issues/39#issuecomment-6879302075)

Reuse evidence where the exact model, endpoint, schema, prompt, controls and
execution contract match. Record the matching scope and remaining gaps,
including SDK and account differences where relevant. Target new checks at
those gaps, including the installed R boundary. Preserve the historical
Standard/Flex design, controls, approvals and reports as archival records.

## Required study conditions

### Generative scoring

All six model/endpoint combinations require both **provider-native asynchronous
Batch** (`batch_native`) and **native structured outputs** for all four rubric
conditions. The IDs below specify the intended design. Current eligibility for
the exact combined conditions remains unverified. Block any required condition
that cannot qualify and refer any study design revision for owner review.
Managed bulk-live, other endpoints or models, and text-based JSON are outside
these production conditions.

| Endpoint | Exact intended model IDs | Native output mechanism to qualify in Batch |
| --- | --- | --- |
| OpenAI Responses | `gpt-6-luna`, `gpt-6.1-terra` | Responses `text.format` |
| Anthropic Messages | `claude-haiku-5-5`, `claude-sonnet-5-5` | Messages `output_config.format` |
| Gemini Developer GenerateContent | `gemini-3.5-flash-lite`, `gemini-3.8-flash` | GenerateContent JSON Schema |

| Condition | Logical assessment requests per essay per model |
| --- | ---: |
| All 12 traits grouped, scores only | 1 |
| All 12 traits grouped, scores and one-sentence explanations | 1 |
| Independent single-trait requests, scores only | 12 |
| Independent single-trait requests, scores and one-sentence explanations | 12 |
| Total before repetitions | **26** |

Keep the four conditions identifiable in the prompt, native schema, normalized
rows and research metadata. Score-only requests omit explanation instructions
and fields. Explanation requests require one sentence per assessed trait. Keep
the full 12-trait group together in both grouped conditions. A provider Batch
job transports keyed requests, each of which can contain multiple trait
assessments. These counts describe requests, with 48 trait-level scores per
essay per model before repetitions.

Omit optional reasoning effort, temperature and top-p from actual study
payloads and verify omission through the installed R/CLI path and on the wire.
Record requested settings and provider-reported controls or usage when
available. Keep unavailable observations missing. Separately test supported
reasoning efforts, custom temperature, top-p, native structured-output
mechanisms, explanation and output-order controls, and service tiers. Expose
the applicable JudgmentLLM controls in `rubricLLM`. Reuse relevant Issue #39
reasoning and temperature configurations within their exact scopes. These
compatibility checks leave the production scoring conditions as defined above.
[Issue #39 reasoning and temperature candidates](../examples/study-native/README.md#reasoning-and-temperature-candidates-pr2-c) ·
[Reasoning controls](reasoning-controls.md) · [Service tiers](service-tiers.md)

### Native Decisions scoring

| Scoring route | Documented model ID | Execution to qualify |
| --- | --- | --- |
| [OpenAI Decisions](openai-decisions.md) | `gpt-6-luna` | Live, including managed `bulk_live` where supported |
| [Gemini Developer Decisions](gemini-decisions.md) | `gemini-decision-1` | Live, including managed `bulk_live` where supported |
| [TypeSafe JEV System One](typesafe-decisions.md) | `jev-1.14.0` | Live, including managed `bulk_live` where supported |

Confirm exact current IDs, eligibility and installed behavior. Prepare and
qualify independent single-question scoring and grouped multi-question scoring
for each route. Confirm the final Decisions experimental grouping before
production execution. Keep provider-native Batch outside the Decisions
requirement unless the provider introduces it and JudgmentLLM qualifies it.
Shape the original rubric into native score questions while preserving
descriptors, ordered levels and substantive instructions. Preserve native
selected categories and complete distributions where available, along with the
separate modal category and probability-weighted expected score. Leave
unavailable probabilities and explanations missing. The dated provider
smokes cover bounded earlier cases. Verify applicability to the original
12-trait rubric, both grouping forms and the installed study versions.
[Prior Decisions evidence](../README.md#native-decisions) ·
[Normalization contracts](data-contracts.md#rubric-results)

The [#123 fixture](https://github.com/shmercer/judgmentllm/pull/123) covers the
original rubric and synthetic essay in independent and grouped Decisions live
runs with intercepted SDK transports. The [#149 preview fixture](https://github.com/shmercer/judgmentllm/pull/149)
checks prepared request commitments on the three routes with a smaller rubric.
The [installed CLI and R regression](../tests/test_decisions_installed_parity.py)
uses the original rubric in managed bulk-live on all three routes. R/jsonlite
joins canonical scores to the saved question and physical provenance, verifies
the same question commitments across twelve independent requests and one
grouped request, and checks native score mappings and usage per request.
These synthetic partitions provide offline evidence. The final grouping and
exact live qualification remain open.

## Prompt caching qualification

Assess caching for each exact model, endpoint and execution mode in the study.
Assess explicit caching jointly with native Batch, native structured outputs,
grouped 12-trait and independent single-trait requests, score-only and
explanation prompts, and omitted generation controls. Assess Decisions live
caching where supported. Prioritize the explicit controls in
[Issue #57](https://github.com/shmercer/judgmentllm/issues/57) and any additional
native Batch dependencies while continuing independent implementation.

Keep stable role, instructions, rubric, applicable output instructions and
reusable exemplars in the eligible prefix where the endpoint permits. Keep
the changing response outside it. Preserve the assessment text without padding
or material edits to meet token thresholds. Measure eligible prefix lengths,
provider-specific limits and mechanisms, expiry, dated prices, and minimum
repetition needed to recover write, storage and other cache costs. Record the
intended policy, exact boundaries, observed reads/writes, applicable costs and
unsupported combinations. Qualify caching where applicable and economically
beneficial. Close an otherwise valid condition with an OFF disposition only
when evidence for its exact model, endpoint, mode and prompt shows provider
ineligibility, an insufficient eligible prefix, or insufficient savings at
the planned repetition. Document any provider-managed caching under OFF.

OpenAI Responses Batch preparation compiles the exact study models with the
`after: output_instructions` marker.
The grouped synthetic fixture verifies the shared prefix for scores only and
scores with explanations. Remote execution and cache qualification remain open.
[Explicit-cache preparation](prompt-caching.md#openai-responses-native-batch-preparation)

The ordinary Anthropic Messages and Gemini Developer GenerateContent Batch
compilers currently require `execution.cache_policy: off`. Missing support
leaves the qualification cell open unless independent route-specific evidence
justifies OFF. The earlier Anthropic native Messages Batch wire fixture enabled
five-minute explicit caching of the whole prompt for `claude-sonnet-4-6`,
outside the study model matrix. A response-excluding prefix still needs
qualification.
[Cache policy and current implementation](prompt-caching.md)

## Qualification and installed R acceptance

1. **Freeze the evidence scope.** Record exact backend source and wheel SHA-256,
   installed R package and SDK versions, date, requested and returned model,
   endpoint/API version, nonsecret account scope, execution mode, applicable tier,
   prompt/schema and configuration commitments, controls, and cache disposition.
   For each of the six generative models, verify the combined native Batch and
   native structured-output behavior across the four conditions. For each native
   Decisions route, verify both grouping forms on the applicable live modes.
2. **Exercise the installed lifecycle.** Use reviewed installed JudgmentLLM and
   `rubricLLM` artifacts with the CLI invoked by `processx` at run or task-group
   granularity. Use the original rubric for equivalent canonical round-trips
   through supported Markdown, YAML/JSON, CSV/TSV and optional Excel formats.
   Assert that all imports and exports preserve the ordered string labels
   `"0"`, `"1"`, and `"2"` and separate numeric codes `0`, `1`, and `2`.
   Check editable templates and full rendered native previews for the four
   conditions. Verify the native preview schema and provider projection
   against the ordered string labels, and verify the separate numeric mapping
   in the rubric bound to the preview.
   Verify configuration, plan, submit, status, collect, recovery and export
   across the required modes. Use focused offline cases for file/job identity
   and integrity, keyed out-of-order and partial results, malformed, conflicting
   and missing rows, original-job reopening from a fresh process, and
   duplicate-safe recovery of uncertain submissions. Verify bounded collection,
   local stop, remote cancellation and retry lineage according to each route's
   documented control contract. Unsupported operations and ineligible requests
   must fail before submission. Check deterministic Decisions request splitting
   against the applicable endpoint limits.
3. **Run a bounded, reproducible synthetic pilot.** Cover the intended design
   through both installed packages after preview and applicable parity checks.
   Use offline fixtures for regression, negative and recovery cases. Reuse
   applicable evidence and fill remaining provider gaps with bounded calls under
   existing authorization. Verify required pathways with representative inputs
   and a small, recorded repetition scope. Full research datasets and production
   request volumes are outside this gate.
4. **Verify research and audit outputs in R.** Consume canonical JSONL and
   R-compatible exports. Preserve character IDs (including leading zeros),
   original and presented order, run/item/trait/task/request/attempt IDs,
   repetitions, grouping, model/endpoint/mode/condition, logical and physical
   request counts, outcomes and errors, categorical and expected scores with
   their score kinds, complete native probabilities and mappings, explanations
   and missing values. In R, assert that category labels remain character
   values, the level and probability maps retain rubric order, and category
   codes remain separate numeric values. Retain manifest,
   exact rendered prompt and response provenance subject to the documented capture
   policy. Keep all attempts in audit history with explicit analysis selection.
   Join usage, caching and cost once per physical observation. Keep unknown
   counters and costs missing and identify the source of any estimates.
   [R interoperability and audit contracts](r-interoperability.md)
5. **Record a dated go/no-go.** Require qualification of all six models and all
   three Decisions routes as scoped above, verified control omission, completed
   cache dispositions, preserved reference materials, installed R integration,
   the reproducible pilot, and complete research and audit exports. Record
   evidence and unresolved cells explicitly. An unqualified required cell
   holds the gate pending qualification or an approved design change.

`rubricLLM` covers direct rubric scoring. The study uses `pairwiseLLM` for
fixed comparative execution and verified result reopening.
JudgmentLLM retains its comparative-judgment support and general regressions.
Broader comparative qualification, unrelated providers, optional FastAPI, PyPI publication and
CRAN acceptance remain outside the study gate. Broader provider and mode parity
continues under the [general roadmap](implementation-plan.md).

## Study-critical work

For new managed cache-off Responses, Messages and Gemini Developer Batch runs
on admitted study configurations, the installed public R packages prepare,
submit and explicitly continue eligible original work using the configured
provider key. Preparation and local status are offline. Continuation checks
the original preparation and credential binding. Uncertain acceptance holds
the affected operation for reconciliation. Collection reads accepted jobs
unless the caller explicitly requests wave advancement.
[Public R workflow](study-handoff/public-r-execution.md#native-batch) ·
[Historical execution gates](archive/2027-01-01-execution.md#execution-gates-by-route)

The historical OpenAI comparative slice for #155 exercises both exact Responses models
with the #39 V3 forced-choice prompts and native schema through the installed
CLI and a synthetic Batch transport. The test covers all 13 independent
criteria, original and reversed presentations, an intentional repeat and
collection from the original accepted job receipt. Probabilities and confidence
remain unknown on the winner-only wire. The installed synthetic CLI records
separate owner consent, an explicit spend ceiling and an independent exact
budget commitment, then consumes the approval for one explicit submit.
Approval and submit on that historical sealed route require a trusted OpenAI Responses Batch
issuer for the conservative billable input bound, pricing and retention.
Public `batch status --refresh`, `batch collect` and `batch resume` use
the original keyring approval and receipts. Comparative scientific retry and
remote cancellation remain gated for that historical scope. The receipt-backed
collector in #181 supplied collection evidence. The bounded managed workflow
is tracked by #112. Exact-job operational authorization and applicable live
qualification remain separate gates.
[OpenAI comparative Batch scope](native-batch.md#receipt-backed-comparative-collection)

The Anthropic Messages slice for #159 adds bounded ordinary comparative
submission and receipt-backed reads on Haiku 5.5 and Sonnet 5.5. Installed
synthetic checks use an original #39 criterion with original, reversed
and repeated occurrences. The original job receipt and named audit cut
bind the results for R consumption. Record actual-provider qualification
separately, including the intended-size unmocked submission and recovery
timing criterion in [#221](https://github.com/shmercer/judgmentllm/issues/221).
[Anthropic comparative Batch scope](native-batch.md#ordinary-comparative-submission-and-collection)

The historical Gemini Developer V15/V16 seals prepare the original #39
comparisons offline for `gemini-3.5-flash-lite` and `gemini-3.8-flash`. The installed
synthetic fixture checks the archived native winner schema, reversed and
repeated occurrences, original receipt recovery and R exports. The comparative
scope on those seals has no keyring or remote operation admission. Managed
ordinary Developer Batch uses its admitted original-job controller. Selected-member
retry on newly sealed managed runs uses the saved-run contract. Authentic
selected-member replay remains a separate evidence requirement.
[Gemini comparative Batch scope](native-batch.md#native-comparative-preparation)

OpenAI has scoped offline Batch compilers for strict native output and explicit
caching on the exact Responses study models. Anthropic V14 prepares native
rubric output for `claude-haiku-5-5` and `claude-sonnet-5-5` with the
[bounded public controls](native-batch.md#anthropic-messages-batch-m5-pr4).
See the native Batch route notes for Gemini
Developer. The current Batch contexts bind a single model. Each frozen model
context needs its own qualification. The installed-CLI parity fixture added
by #117 covers synthetic generative live and managed bulk-live with text
output. These are implementation and fixture
facts. Exact provider eligibility, current account access and the installed
study-mode results still need qualification.
[Native Batch route boundaries](native-batch.md) ·
[Installed parity fixture](../tests/test_bulk_live_sdk.py)

For Anthropic, the qualification-only private carrier and installed CLI synthetic tests exercise each exact model
with a native rubric schema. The offline admission fixture binds one-time
consent and the selected synthetic credential to the exact seal for one shard.
The submitting owner commits the link from that approval to the exact create
intent and acknowledgment. A fresh process checks the link before resolving the
same item, key and routing. An unresolved create without a receipt stays
partial without a credential lookup or another submit. The pinned
SDK fixture covers credential-scoped header omission and an explicit workspace
header. The collector retains valid rows and their usage across a withheld row
and replay. The installed bridge binds a synthetic one-job policy including
explicit spend, output and retention bounds. Its production policy issuer
requires separate approval of the exact credential, scope and permitted
operations in that carrier. Native explicit-cache cases retain their separate
qualification controller. Live qualification requires separate authorization
for the exact Batch scope.
[Installed Anthropic CLI tests](../tests/test_anthropic_study_batch_cli.py) ·
[Native Batch admission fixture](native-batch.md#submission-cancellation-and-recovery) ·
[Study credential review workflow](../examples/study-native/live-qualification.md#review-evidence-and-bind-the-account)

| Track | Remaining work |
| --- | --- |
| [JudgmentLLM #112](https://github.com/shmercer/judgmentllm/issues/112) | Integrate evidence and record Gate B against this specification. |
| [JudgmentLLM #113](https://github.com/shmercer/judgmentllm/issues/113) | Qualify Decisions live scoring and both grouping forms. Reuse the documented bounded adapter evidence where it matches. |
| [JudgmentLLM #114](https://github.com/shmercer/judgmentllm/issues/114) · [#103](https://github.com/shmercer/judgmentllm/issues/103) | Establish native Batch activation, native schema eligibility and exact installed lifecycle evidence for all six generative models. |
| [JudgmentLLM #57](https://github.com/shmercer/judgmentllm/issues/57) | Build on the scoped offline explicit-cache candidate. Prove applicable Batch/cache/structured-output combinations and economics, and document OFF dispositions. |
| [JudgmentLLM #115](https://github.com/shmercer/judgmentllm/issues/115) · [rubricLLM #17](https://github.com/shmercer/rubricLLM/issues/17) · [rubricLLM #31](https://github.com/shmercer/rubricLLM/issues/31) | Continue offline R engineering in parallel, pin the installed backend contract, then verify the study pilot and exports. The rubricLLM roadmap should link its planned `docs/study-integration.md` to this specification and track wrapper-specific acceptance there. |

See the [backend and R handoff](rubricllm-study-handoff.md) for sequencing.
