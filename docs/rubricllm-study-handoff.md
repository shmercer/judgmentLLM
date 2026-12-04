# Study-specific JudgmentLLM → rubricLLM handoff (2026-12-04)

**Status: proposed milestone resequencing, pending review.** Parent: [#112](https://github.com/shmercer/judgmentllm/issues/112); study live route qualification [#113](https://github.com/shmercer/judgmentllm/issues/113); native Batch activation [#114](https://github.com/shmercer/judgmentllm/issues/114); R package [#115](https://github.com/shmercer/judgmentllm/issues/115); existing collector [#103](https://github.com/shmercer/judgmentllm/issues/103). This document supplements, rather than erases, the historical milestones and immutable evidence.

## Objective and required execution matrix

Prepare `rubricLLM` (an independent R package using JudgmentLLM's installed CLI through `processx`) for a planned **ordinal rubric scoring** study. The study covers six routes across four configured providers (`openai`, `anthropic`, `gemini`, `typesafe`).

| Endpoint | Single live | Managed `bulk_live` | Provider-native async Batch |
| --- | --- | --- | --- |
| OpenAI Responses | Required | Required | Required, if exact model supports it |
| OpenAI Decisions | Required, grouped multi-score | Required, grouped | Unsupported in currently implemented route: do **not** emulate native Batch |
| Anthropic Messages | Required | Required | Required, if exact model supports it |
| Gemini Developer generateContent | Required | Required | Required, if exact model supports it |
| Gemini Developer Decisions | Required, grouped multi-score | Required, grouped | Unsupported in current route |
| TypeSafe Jev System One | Required, grouped multi-score | Required, grouped | Unsupported/unestablished in current route |

*Managed bulk-live uses ordinary real-time requests with durable scheduling and may group multiple rubric questions into one request for Decisions/Jev. It is not the provider's discounted/asynchronous native Batch.* Preserve this distinction in package methods, results, pricing, documentation and analysis.

Vertex Gemini, OpenAI Chat Completions, Together, Ollama, explicit prompt caching [#57](https://github.com/shmercer/judgmentllm/issues/57), automated model catalog, PyPI alpha, and M7 FastAPI are **not** prerequisites for this study; their previously approved roadmaps remain in force. If the study later explicitly selects Vertex, treat it as an additional independently qualified route with its own native Batch gate. Do not silently narrow the scope of any separately agreed public alpha.

## New milestones and decision gates

**M5-S (study backend completion, in progress).** Gemini partial-row collection ([#104](https://github.com/shmercer/judgmentllm/pull/104)) and Anthropic row isolation ([#110](https://github.com/shmercer/judgmentllm/pull/110)) are merged offline foundations. #104 is in the reviewed base. #110 landed separately after that base and leaves Anthropic V14 public remote controls disabled. Use these foundations for remaining collector and recovery work tracked in #103. Activate and qualify required native Batch for eligible OpenAI Responses, Anthropic Messages and Gemini Developer generateContent. Verify all six routes in single live and managed `bulk_live` with current presentation and exact model-specific capabilities. Live readiness requires its own current evidence.

**M6A (rubricLLM engineering).** Follow the published rubricLLM authoring/parity specification. Start with offline R0, then R1, while M5-S proceeds concurrently. Use offline synthetic fixtures and the Gate A backend pin for installed CLI work. Use the CLI through `processx` at run or task-group granularity for configuration, validation, planning, preview, rubric scoring, status/resume/recovery, managed `bulk_live`, supported native Batch operations and export. Python owns execution and serialization, and ordinary R use requires only the installed CLI and file contracts.

Scope native Batch submit, status, collect and recovery to the documented route and admission conditions. Waiting is bounded `batch collect --wait` on already accepted jobs. Expose local stop where supported. Check remote cancellation and explicit task retry only where the installed public route supports them, and report unsupported operations explicitly. Gemini V16 disables remote cancel and task retry. Anthropic V14 disables public remote controls. See the [CLI wait contract](cli-spec.md#m5-pr3-openai-batch-dispatch), [Gemini V16 controls](cli-spec.md#gemini-developer-batch-execution-intent) and [Anthropic V14 controls](native-batch.md#anthropic-messages-batch-m5-pr4).

**Study integration and qualification (Gate B).** Complete the exact native backend previews and parity required by the rubricLLM authoring/parity specification before the final six-route pilot. Run the pilot with an installed JudgmentLLM wheel and an installed `rubricLLM` package, using deterministic synthetic inputs and bounded, separately authorized, key-safe real provider calls. Freeze the exact study-support matrix and provide a written go/no-go report before production research-data submission. If any required route or mode lacks qualification, explicitly exclude it or revise the study design. Mode and endpoint substitutions require an explicit design decision.

**Broader milestones and public alpha.** M6A covers the study-specific part of M6. The broader M6 R wrapper, catalog and documentation, other provider and optional cache work, and M7 loopback FastAPI follow their existing scopes. The first public Python/CLI alpha retains its separate [post-M5 go/no-go](alpha-release-readiness.md) and intended provider scope.

## Gates and acceptance criteria

### Gate A: begin R package engineering

Pin the exact reviewed wheel built from a merged backend revision. Record the full source commit SHA, wheel filename and SHA-256, and the supported public contract and schema versions used by the wrapper. Check the installed executable offline against that pin and the required typed RunSpec versions, CLI commands and JSON response shapes, and normalized JSONL/R-friendly CSV and relevant audit schemas. Use existing strict R/jsonlite interoperability evidence for the supported workflows, including durable status/resume. For example, reopening Gemini V16 runs requires a V16-aware binary. The package version and CLI envelope version alone cannot establish support for that contract. Gate A covers offline R engineering with synthetic data. See the [Gemini V16 compatibility boundary](native-batch.md#gemini-developer-batch-synthetic-lifecycle).

### Gate B: approve production study scoring

Require dated verification tied to the exact reviewed backend artifact and commit SHA, installed R package version, SDK versions, model names, credential route, API endpoint, input/presentation revision and requested configuration:

1. Same researcher-defined ordinal rubric, descriptors, trait identities, scoring levels (common 2–10 for cross-route tests), exemplars and source essays, with no silent template normalization or provider-specific changes that undermine comparability. Record any unavoidable provider-specific prompts, question structures and grouping. Independently scored and jointly grouped multi-trait outputs are different experimental configurations.
2. Generative structured output: explicitly verify native schema eligibility against current revision 2, plus text fallback only as a separately identified study condition. Decisions scores report native per-level probabilities, if provided, and selected/category versus mode/expected scores separately. Generative endpoints lacking a probability vector report missing data, **not** invented distributions or artificial expected scores.
3. Qualify single live and bounded managed `bulk_live` on all six routes. Verify realistic grouped score questions and request splitting for Decisions/Jev. R reports route, execution mode, grouping, logical count and physical count, with usage and cost counted once per physical request.
4. For required and supported native Batch configurations, use installed CLI and R consumption to verify file/job identity and integrity, original-job reopening from a fresh process, bounded `batch collect --wait` where supported, partial successes/errors, malformed/conflicting/missing rows and duplicate-safe handling of uncertain submissions. Verify local stop, remote cancellation and explicit eligible retry lineage only where the documented public contract supports each operation. Verify explicit rejection for unsupported operations and fail before submission on unsupported model, endpoint, generation or structured-output combinations. Rejection of an unsupported control establishes that boundary. A required native Batch route still needs successful qualification of its supported lifecycle.
5. Stable character/item, rubric/trait, task, request, attempt and run IDs; exact source and rendered prompts; original audit history; provenance, errors and partial/missing outcomes. Capture/student-data retention and cost controls must be explicit.
6. After the specified exact native backend previews and parity, complete a successful six-route pilot through the installed wheel and R package. Include offline negative cases and bounded, separately authorized provider calls with synthetic inputs covering single live and managed `bulk_live` across all six routes and native Batch where required and supported. Cross-run score comparisons belong to study analysis.
7. Report actual provider availability, evidence links, backend artifact and package versions, unresolved limitations and a reproducible setup. Current live acceptance requires current live evidence.

**Authorization:** Roadmap and tests do not approve new credentials, paid API calls, merges, production student writing, package publication or any change to GitHub branch protections. Preserve existing authorizations and safety boundaries.

## Proposed PR program

| Track | Independently reviewable PR |
| --- | --- |
| M5-S1 | Address remaining collector/recovery gaps under #103 and narrowly scoped provider repairs, building on merged #104 and #110 |
| M5-S2 | Qualify OpenAI Responses native Batch and parity to current study rubric |
| M5-S3 | Activate and qualify Anthropic Messages native Batch |
| M5-S4 | Qualify Gemini Developer generateContent native Batch with approved credential selection |
| M5-S5 | Current-presentation study live + managed bulk-live route matrix, exact output and R/audit acceptance |

The table lists backend deliverables. The published rubricLLM authoring/parity specification governs R-package sequencing, tracked in [#115](https://github.com/shmercer/judgmentllm/issues/115). Continue separate review and merge of #109 and #111 under normal checks. Keep provider-specific branches independent where feasible; use small focused PRs and Standard verification plus applicable R/native Extended gates. Do not introduce the former risk-based CI or broad repeated qualifications.

## Planning cadence (estimates, not deadlines)

- **December 4, 2026:** Start offline R0 in parallel with M5-S. Begin R1 after R0, using the Gate A pin for installed backend work.
- **Approx. December 11–18:** Mock-capable R prototype, conditional on implementer capacity.
- **Approx. December 18–January 8 or later:** Gate B candidate, conditional on required native Batch activation, current single live and managed `bulk_live` qualification, exact native backend previews and parity, and the installed wheel and R package pilot.
- **Research-data start:** only after written Gate B acceptance. Holiday availability and external vendor behavior may push this later.

Maintain one versioned readiness table; update it on acceptance evidence rather than projecting a merged PR into a live-qualification claim.
