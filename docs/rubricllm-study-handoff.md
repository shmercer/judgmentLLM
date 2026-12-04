# Study-specific JudgmentLLM → rubricLLM handoff (2026-12-04)

**Status: proposed milestone resequencing, pending review.** Parent: [#112](https://github.com/shmercer/judgmentllm/issues/112); study live route qualification [#113](https://github.com/shmercer/judgmentllm/issues/113); native Batch activation [#114](https://github.com/shmercer/judgmentllm/issues/114); R package [#115](https://github.com/shmercer/judgmentllm/issues/115); existing collector [#103](https://github.com/shmercer/judgmentllm/issues/103). This document supplements, rather than erases, the historical milestones and immutable evidence.

## Objective and required execution matrix

Prepare `rubricLLM` (an independent R package using JudgmentLLM's installed CLI through `processx`) for a planned **ordinal rubric scoring** study. The study uses *six endpoints across five provider families*:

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

**M5-S (study backend completion, in progress):** Finish current open #103 and #110 provider collection slices; complete required native Batch route activation for eligible OpenAI Responses, Anthropic Messages and Gemini Developer generateContent. Verify all six study endpoints in live and managed `bulk_live` with *current* presentation and model-specific capabilities. A merged adapter or historical scoped live test is not equivalent to current production readiness.

**M6A (rubricLLM engineering, may begin immediately):** Build the independent R package against the existing versioned CLI/file contracts, with a backend version pin and a package/backend compatibility check. Start with entirely offline synthetic fixtures while M5-S proceeds concurrently. Implement ordinary workflow (configuration, validation, planning, prompt preview, rubric scoring, status/resume/recovery, native Batch submit/status/wait/collect/cancel, managed bulk-live and export). Do not start Python for each judgment, reproduce Python scoring/serialization in R, or require reticulate/HTTP.

**Study integration and qualification (Gate B):** Perform a single cross-provider installed CLI + real R package pilot with deterministic *synthetic inputs* and bounded, separately authorized, key-safe real provider calls. Freeze the exact study-support matrix and provide a written go/no-go report before production research-data submission. If any required route/mode is not qualified, explicitly exclude it or revise the design; do not silently substitute modes or endpoints.

**M6B and M7 (later):** Existing broad catalog, beginner/release docs, additional providers, optional cache, public alpha and loopback FastAPI remain separate. M6A is a partial milestone; it does not satisfy all existing M6 public-release acceptance.

## Gates and acceptance criteria

### Gate A: begin R package engineering

Available now from existing merged backend: installed CLI, typed RunSpec, versioned JSON control responses, durable run/status/resume, normalized JSONL/R-friendly CSV, and real offline R/jsonlite interop evidence. This licenses R *engineering*, **not** use of research data.

### Gate B: approve production study scoring

Require dated verification at the exact study backend release/commit, SDK versions, model names, credential route, API endpoint, input/presentation revision and requested configuration:

1. Same researcher-defined ordinal rubric, descriptors, trait identities, scoring levels (common 2–10 for cross-route tests), exemplars and source essays, with no silent template normalization or provider-specific changes that undermine comparability. Record any unavoidable provider-specific prompts, question structures and grouping. Independently scored and jointly grouped multi-trait outputs are different experimental configurations.
2. Generative structured output: explicitly verify native schema eligibility against current revision 2, plus text fallback only as a separately identified study condition. Decisions scores report native per-level probabilities, if provided, and selected/category versus mode/expected scores separately. Generative endpoints lacking a probability vector report missing data, **not** invented distributions or artificial expected scores.
3. Realistic grouped score questions and request splitting for Decisions/Jev; bounded managed bulk-live through accepted live adapters; native Batch only where supported. R reports route, execution mode, grouping, logical count, physical count and physical usage/cost once, not duplicated per rubric trait.
4. Native Batch: prove file/job identities and integrity, original-job reopening, partial successes/errors, malformed/conflicting/missing rows, cancel/stop/restart, explicit eligible retry lineage and no duplicate uncertain submission, with installed CLI and R consumption. Verify required supported model+endpoint+generation/structured output configurations; fail early if unsupported.
5. Stable character/item, rubric/trait, task, request, attempt and run IDs; exact source and rendered prompts; original audit history; provenance, errors and partial/missing outcomes. Capture/student-data retention and cost controls must be explicit.
6. A successful installed-wheel + R package pilot across the required routes, including mock negative cases and real bounded authorized synthetic live/batch smoke. A cross-run comparison of scores is a study-analysis question; no assertion that different models or stochastic calls produce equal scores.
7. Report actual provider availability, evidence links, backend and package versions, unresolved limitations and a reproducible setup. Missing live acceptance cannot be replaced by synthetic/SDK fixtures or historical revision-1 evidence.

**Authorization:** Roadmap and tests do not approve new credentials, paid API calls, merges, production student writing, package publication or any change to GitHub branch protections. Preserve existing authorizations and safety boundaries.

## Proposed PR program

| Track | Independently reviewable PR |
| --- | --- |
| M5-S1 | Complete #103 Anthropic and Gemini row isolation/recovery and existing narrowly scoped provider repairs |
| M5-S2 | Qualify OpenAI Responses native Batch and parity to current study rubric |
| M5-S3 | Activate and qualify Anthropic Messages native Batch |
| M5-S4 | Qualify Gemini Developer generateContent native Batch with approved credential selection |
| M5-S5 | Current-presentation study live + managed bulk-live route matrix, exact output and R/audit acceptance |
| R1 | Independent `rubricLLM` package skeleton, backend discovery/compatibility, offline validate/plan/preview |
| R2 | Typed rubric inputs, live/bulk-live execution, status/resume/error handling |
| R3 | Native Batch lifecycle plus fresh-process original-job recovery |
| R4 | Study-facing normalized scores, audit/attempt selection and provenance/usage exports |
| R5 | Installed R package cross-provider synthetic/live pilot and research-use qualification report |

These are deliverable-based PRs, **not** promised PR numbers. Existing open #109, #110 and #111 remain separately reviewed/merged under normal checks. Keep provider-specific branches independent where feasible; use small focused PRs and Standard verification plus applicable R/native Extended gates. Do not introduce the former risk-based CI or broad repeated qualifications.

## Planning cadence (estimates, not deadlines)

- **December 4, 2026:** Gate A; start R1 in parallel with M5-S.
- **Approx. December 11–18:** Mock-capable R prototype, conditional on implementer capacity.
- **Approx. December 18–January 8 or later:** Gate B candidate, conditional on native Batch activation, exact-model/presentation live verification, R end-to-end evidence and any provider-side changes.
- **Research-data start:** only after written Gate B acceptance. Holiday availability and external vendor behavior may push this later.

Maintain one versioned readiness table; update it on acceptance evidence rather than projecting a merged PR into a live-qualification claim.
