# Study-specific JudgmentLLM → rubricLLM handoff (2026-12-04)

The [study qualification specification](study-qualification.md) defines the
experimental conditions and readiness criteria. This handoff tracks the backend
and R work through [#112](https://github.com/shmercer/judgmentllm/issues/112),
[Decisions live #113](https://github.com/shmercer/judgmentllm/issues/113),
[native Batch #114](https://github.com/shmercer/judgmentllm/issues/114) and
[R integration #115](https://github.com/shmercer/judgmentllm/issues/115).

## Milestones and decision gates

**M5-S (study backend completion).** Build on the merged Gemini partial-row
collection and Anthropic row isolation work for remaining recovery gaps.
Qualify native Batch with native structured outputs on all six specified
generative models. Qualify live scoring with independent and grouped questions
on the three native Decisions routes, including managed `bulk_live` where
supported. Assess study-specific cache eligibility and economics in parallel
with mode qualification.
[Gemini #104](https://github.com/shmercer/judgmentllm/pull/104) ·
[Anthropic #110](https://github.com/shmercer/judgmentllm/pull/110) ·
[Recovery #103](https://github.com/shmercer/judgmentllm/issues/103) ·
[Caching #57](https://github.com/shmercer/judgmentllm/issues/57)

**M6A (rubricLLM engineering).** Follow the published rubricLLM authoring/parity specification. Start with offline R0, then R1, while M5-S proceeds concurrently. Use offline synthetic fixtures and the Gate A backend pin for installed CLI work. Use the CLI through `processx` at run or task-group granularity for configuration, validation, planning, preview, rubric scoring, status/resume/recovery, managed `bulk_live`, supported native Batch operations and export. Python owns execution and serialization, and ordinary R use requires only the installed CLI and file contracts.

Scope native Batch submit, status, collect and recovery to the documented route and admission conditions. Waiting is bounded `batch collect --wait` on already accepted jobs. Expose local stop where supported. Check remote cancellation and explicit task retry only where the installed public route supports them, and report unsupported operations explicitly. Gemini V16 disables remote cancel and task retry. Anthropic V14 provides public remote controls for the bounded ordinary Haiku and Sonnet rubric scopes. See the [CLI wait contract](cli-spec.md#m5-pr3-openai-batch-dispatch), [Gemini V16 controls](cli-spec.md#gemini-developer-batch-execution-intent) and [Anthropic V14 controls](native-batch.md#anthropic-messages-batch-m5-pr4).

**Study integration and qualification (Gate B).** Complete the exact native
backend previews and applicable parity checks before the bounded synthetic
pilot through an installed JudgmentLLM wheel and installed `rubricLLM`. Use
the study specification for the required modes, evidence, and written go/no-go.

**Broader milestones and public alpha.** M6A covers the study-specific part of M6.
Broader provider, execution-mode and R parity, the catalog, documentation and M7
loopback FastAPI continue under the [implementation plan](implementation-plan.md).
The first public Python/CLI alpha retains its separate
[post-M5 go/no-go](alpha-release-readiness.md).

## Gates and acceptance criteria

Installed R and ordinary Python/CLI callers share the
[public execution intent contract](public-execution.md). The first backend
slice covers grouped OpenAI Decisions rubric start and eligible resume in
live and managed bulk-live. Pin the reviewed merged wheel before adopting
that path in rubricLLM. Existing Batch seals and their recovery controls
remain in effect while each Batch execution slice is reviewed.

### Gate A: begin R package engineering

Pin the exact reviewed wheel built from a merged backend revision. Record the full source commit SHA, wheel filename and SHA-256, and the supported public contract and schema versions used by the wrapper. Check the installed executable offline against that pin and the required typed RunSpec versions, CLI commands and JSON response shapes, and normalized JSONL/R-friendly CSV and relevant audit schemas. Use existing strict R/jsonlite interoperability evidence for the supported workflows, including durable status/resume. Reopening Gemini V16 runs requires a V16-aware binary. The package version and CLI envelope version alone cannot establish support for that contract. Gate A covers offline R engineering with synthetic data. See the [Gemini V16 compatibility boundary](native-batch.md#gemini-developer-batch-synthetic-lifecycle).

For [#129](https://github.com/shmercer/judgmentLLM/issues/129) and
[rubricLLM #35](https://github.com/shmercer/rubricLLM/issues/35), record two
checks against the pinned wheel. Verify V16 preparation and plain `batch status`
with credentials and optional runtimes absent. Verify sealed controls on Linux
through the backend's opt-in GNOME Keyring path with synthetic fixtures. Under
separate live authorization, the operator records the original approval in the
backend. The R wrapper calls the documented sealed controls with the exact
store, run and manifest SHA-256, and lets the backend resolve the originally
selected item and receipt. See the [installed CLI contract](cli-spec.md#gemini-developer-batch-execution-intent).

For [#134](https://github.com/shmercer/judgmentLLM/issues/134) and
[rubricLLM #13](https://github.com/shmercer/rubricLLM/issues/13), use the exact
approved seal for OpenAI Responses study submit and receipt recovery. The
wrapper can pass the original store, run ID and seal. The store owner supplies
the credential and records approval through the backend. For ordinary
single-job Responses Batch use the published eligible-failure retry contract
with the original credential and a verified saved audit. Pin the reviewed
merged backend wheel before adopting that command. Study-approved jobs
continue to use receipt-backed recovery.
[Study CLI contract](cli-spec.md#openai-responses-study-admission) ·
[Ordinary retry CLI contract](cli-spec.md#retry-eligible-openai-responses-batch-failures)

For [#144](https://github.com/shmercer/judgmentllm/issues/144) and
[rubricLLM #30](https://github.com/shmercer/rubricLLM/issues/30), read the
OpenAI Decisions retry disposition for live and managed bulk-live from the installed CLI.
Exit 2 with `error.category: retry_account_unverified` and
`error.retryable: false` means the backend withheld the retry because the
original account could not be verified. The wrapper can surface that disposition
and continue to inspect and export the original attempts.
[Installed CLI retry contract](cli-spec.md#explicit-subset-retries)

### Gate B: approve production study scoring

Apply the [qualification and installed R acceptance criteria](study-qualification.md#qualification-and-installed-r-acceptance).
Record the evidence against the reviewed artifacts and exact study cells.
Prior live evidence can satisfy the parts of a cell where scope matches.
Broader generative live and managed bulk-live parity continues as general
qualification work. Follow the study specification's live authority and
synthetic-data limits.

## Proposed PR program

| Track | Independently reviewable PR |
| --- | --- |
| M5-S1 | Address remaining collector/recovery gaps under #103 and narrowly scoped provider repairs, building on merged #104 and #110 |
| M5-S2 | Qualify OpenAI Responses native Batch with the native study schemas |
| M5-S3 | Activate and qualify Anthropic Messages native Batch with the native study schemas |
| M5-S4 | Qualify Gemini Developer GenerateContent native Batch with the native study schemas and approved credential selection |
| M5-S5 | Qualify the native Decisions live rubric matrix and both grouping forms |
| In parallel | Assess study caching and qualify beneficial combinations through #57 and applicable Batch dependencies |

The table lists backend deliverables. The published rubricLLM authoring/parity specification governs R-package sequencing, tracked in [#115](https://github.com/shmercer/judgmentllm/issues/115). Continue separate review and merge of #109 and #111 under normal checks. Keep provider-specific branches independent where feasible; use small focused PRs and Standard verification plus applicable R/native Extended gates. Do not introduce the former risk-based CI or broad repeated qualifications.

## Planning cadence (estimates, not deadlines)

- **December 4, 2026:** Start offline R0 in parallel with M5-S. Begin R1 after R0, using the Gate A pin for installed backend work.
- **Approx. December 11–18:** Mock-capable R prototype, conditional on implementer capacity.
- **Approx. December 18–January 8 or later:** Gate B candidate, conditional on required native Batch activation, native structured outputs, Decisions live qualification, cache dispositions, exact native previews and applicable parity, and the installed wheel and R package pilot.
- **Research-data start:** only after written Gate B acceptance. Holiday availability and external vendor behavior may push this later.

Maintain one versioned readiness table; update it on acceptance evidence rather than projecting a merged PR into a live-qualification claim.
