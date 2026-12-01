# Phased implementation and verification plan for Codex

**Rule:** Implement one milestone per small pull request or coherent series of PRs, with the acceptance conditions below. After each milestone, revise `docs/design-spec.md` if evidence requires a change. Do not quietly scope out accepted features; record deferrals explicitly. Milestone 7 (FastAPI) is a **committed, late-stage deliverable** after Milestones 0-6. The FastAPI dependency remains optional for users; early library/CLI prereleases do not need to wait for the HTTP interface.

**First public PyPI alpha — superseded schedule, Issue #61 (2026-11-15):**
Continue [release-readiness work](alpha-release-readiness.md) in parallel, but
defer publication until an **explicit post-Milestone-5 go/no-go** reviews batch
and managed bulk-live readiness, intended supported providers and release evidence.
This replaces the earlier permission to publish after M3/M4 without M5; finishing
M5 does not automatically authorize alpha. The existing intended all-provider
live-qualification requirement, including Together/Ollama, is retained for that
review rather than silently removed. M6's catalog/thin R wrapper and M7's local
FastAPI remain committed later work; existing R/export and safety gates remain.

## Development acceptance and release qualification

The [risk decision table](ci-optimization.md) is authoritative for new PRs.
It supersedes the verification frequency in historical phase records below.
Use the existing fast/PR profiles and protected-base hosted acceptance; unknown
or shared/security/CI changes escalate. Linux/Python 3.11 supplies full functional
coverage when required, with applicable real R/jsonlite gates. High-risk PRs add
representative Windows/macOS verification and all seven strict Linux R gates.
Do not duplicate these with a universal seven-lane local campaign or 49 R runs.

Release/compatibility milestones require Level 4 comprehensive platform/Python,
R, packaging, coverage/regression and resource verification, plus the independent
installed compatibility, scale/reproducibility and alpha-readiness gates.
Synthetic offline acceptance never establishes live model qualification or grants
provider-call/publication authority. Keep existing test assertions, historical
fixtures, exact source provenance and resource limits. Record failed and deferred
checks separately from passed checks; retain historical evidence unchanged.

The [baseline audit](ci-test-audit.md), [requirement map](../ci/verification-map.json)
and [local CI guide](local-ci.md) describe retained guarantees and the optional
complete grid. The CI modernization itself is Level 3; focused enforcement tests
and one representative hosted campaign suffice. No repeated full-grid benchmark
study is required. Gemini Developer Phase 5C has its separate implementation and
review boundary below.

## Milestone 0 - Repository and engineering baseline

- Create public GitHub repo `shmercer/judgmentllm` (target), MIT, `main` branch, issue templates optional.
- Confirm PyPI distribution-name availability and ownership before release (not independently verified; a pending Trusted Publisher does not reserve the name).
- Add Python src layout, `pyproject.toml` using Hatchling, `uv` for dev, optional provider extras + `[all]`, CLI entry point and a minimal typed package import.
- Add CI across Linux, Windows, macOS with Python 3.11 and current stable Python; Ruff, Pyright, pytest, package build; generate coverage and upload to Codecov after app connection.
- Add offline synthetic tests and install/import/`--help` smoke tests.

**Acceptance:** Fresh clone can run `uv sync --all-extras --group dev`, lint, type checks, tests and wheel build offline (other than installing dependencies); wheel installs and `judgmentllm --help` works; no secrets in CI. Public release is not required yet.

## Milestone 1 - Data contracts, rubrics, results, prompts

Implemented in `0.1.0a2`; see [public Python API](python-api.md) and [verification record](milestone-1-verification.md). Milestone 1 planning is structural; Milestone 2 adds exact source counts and persistent mock execution. Token/cost estimates remain unknown. Provider-selected and distribution-derived modal categories are separate, and probability-sum tolerance is configurable.

- Implement Pydantic models for ResponseItem, Trait, Level, Rubric, Exemplar, PairTask, RunSpec and normalized result types; version schemas.
- Validate ordered levels and explicit/default numeric coding, duplicate IDs, unknown config keys, and explanation capability requirements.
- Implement built-in score-only, score+explanations and pairwise templates; beginner plain-text placeholders and sandboxed advanced Jinja2; offline preview and schema validation.
- Implement stable deterministic task IDs and request grouping plan; independent scoring default; grouped and auto strategies explicit.
- Read CSV/JSONL input and YAML/JSON configs; write normalized JSONL, export CSV.
- Revalidate current result data before canonical serialization and derived R-compatible pairwise/rubric CSV exports. Preserve all attempts, failures, ties, original/presented orientations, score kinds, full probabilities, and character IDs; do not silently repair, deduplicate, infer winners, or select analysis attempts.
- Establish the required Python-to-R interoperability baseline: Python generates synthetic audit exports, base R imports them with explicit types/missing values, and `jsonlite` recovers complete probability distributions. Run this credential-free check in required CI on Ubuntu/Python 3.11. An R dependency is not added to the Python core; mandatory `pairwiseLLM` integration and the R wrapper remain Milestone 6.

**Acceptance:** End-to-end *offline* tests build a multi-trait rubric from example files, render exact prompts, compute mapped expected scores from synthetic probability distributions, reject invalid category labels and missing placeholders, and retain all selected exemplars in original order. Actual Python-generated pairwise and rubric exports pass the required R/`jsonlite` smoke test, including leading-zero IDs, reversed presentations, binary wins, observed ties, unsuccessful records, multiple attempts with explicit analysis selection, differing/nonuniform scales, selected versus modal categories, and categorical versus expected scores. Invalid top-level/nested/model-copy mutations fail export. Missing R/`jsonlite` or failed applicable interoperability tests cannot be treated as acceptance; the baseline does not require `pairwiseLLM` until Milestone 6.

## Milestone 2 - Execution engine and persistence (mock provider)

The [approved detailed plan](milestone-2-execution-plan.md) preserves the six
subphases. Subphase 1 provides the [internal persistence contracts](persistence-contracts.md)
only; Subphase 2 now supplies immutable source freezing/indexing, complete
executable input manifests, capture policies and independently verified reopening.
Subphases 3–4 implement mock execution, grouped outcomes, retries, cancellation
and immutable exports; Subphase 5 exposes public Python/CLI lifecycle controls
and installed-CLI R acceptance. Subphase 6 scale tooling is implemented;
exact-source qualification is recorded in the external ledger defined below.
Real providers remain later milestones.
See the [scale qualification record](milestone-2-subphase-6-verification.md),
[source-preparation verification record](milestone-2-subphase-2-verification.md) and
[Subphase 1 verification record](milestone-2-subphase-1-verification.md).

Begin Subphase 2 with the generation configuration, capability-validation and
manifest-commitment foundation. Generation-only retained fixtures do not complete
source freezing, complete manifest construction, preflight or operational resume.
See the [generation verification and source-preparation handoff](milestone-2-generation-verification.md).

- Implement SQLite registry for runs, requests, tasks, batches, attempts and artifact hashes; immutable manifest on submit; resume states.
- Add optional strict `RunSpec.generation` with `temperature`, `top_p`, and `max_output_tokens`, separate from execution controls and the pairing/orientation seed. Preserve unspecified values and existing no-generation serialization, structural IDs and diagnostics. Document typed adapter-owned extensions for top-k, stop sequences, penalties, generation seed and reasoning/thinking controls without accepting arbitrary provider JSON.
- Validate model/endpoint-specific parameter support, bounds and combinations; reject known incompatibilities and report unknown support without implying qualification. Freeze requested generation identity separately from capability evidence and revalidate current restrictions before submission/resume. Include requested controls in complete manifests and exact prepared payload identities as preparation is implemented; reject changed controls under the original frozen specification.
- Before submission, capture immutable hashes of original input content, exact rendered prompts, and exact provider request payloads. Structural task/request IDs are not content hashes. Detect changed referenced text during resumption and refuse to reuse a submission identity for changed content; preserve all original task/pair/request/attempt IDs.
- Preserve the R audit/export contracts throughout execution and resumption, including presented orientation, score kinds, complete probabilities, and all attempts. Full R bridge/wrapper work remains Milestone 6.
- Implement async bounded execution plus clean synchronous wrappers; bounded retry/backoff for transport failures; explicit completed-output retry.
- Implement `validate`, `plan`, `run`, `resume`, `runs list`, `runs status --run RUN_ID`, and `results export` CLI via shared library.
- Establish the versioned JSON control contract in [cli-spec.md](cli-spec.md) for R/process callers across validation, planning, submission, status, resumption, and export. Machine-readable mode writes only control JSON to stdout, sends diagnostics to stderr, uses documented predictable exit codes, and supports noninteractive operation. Control responses distinguish command success/partial/error from durable run state and return durable run IDs and artifact references rather than requiring an open process or an always-running Python service.
- Add cost/token estimate interface with unknown values preserved, prompt caching policies and capability validation interfaces.

**Acceptance:** Content-change fixtures verify input/prompt/payload hashes, changed referenced text is detected on resume, and old submission identities are never blindly reused for changed content while original JudgmentLLM IDs are retained. Mock provider can process synthetic large streamed inputs with limited RAM; interrupted run resumes with no duplicate completed tasks; out-of-order and partial task results are correctly matched; ambiguous batch submission never blindly reissues a remote request; raw/prompt capture and redaction work. Required offline R tests invoke the installed CLI against mock execution, parse the versioned JSON control responses, retain durable IDs/artifact paths, terminate the original Python process, and then query status, resume, and export in later processes. Python and CLI reuse the same services; R requires no resident Python process or HTTP server, and existing export/score/provenance guarantees remain intact.

**Generation foundation acceptance:** Offline tests cover strict schemas,
boundary and combination validation, scoped unknown capabilities, sparse
serialization, hashing, immutable commitment retention and resume compatibility.
No-generation fixtures preserve Milestone 1 IDs/serialization and add no
generation warnings, including strict mode. Capability-evidence changes preserve
requested identity; newly known restrictions still block continuation. Actual
Python-generated generation provenance is consumed in the required R/jsonlite
gate. Generation-only fixtures do not establish complete preparation by
themselves; the separate immutable-preparation acceptance covers executable
manifests. Real-provider request builders remain later milestones.

### Milestone 2 implementation status

Mock execution integrates immutable preparation, exact payload commitments,
bounded workers/queues, independent acceptance evidence and conservative recovery.
Grouped salvage, explicit subset retries, cancellation, immutable exports, public
Python services and installed CLI controls are implemented. Seven strict
R/jsonlite gates cover file exports through independent installed-CLI lifecycle
operations. Development/PR acceptance follows the [risk policy](ci-optimization.md).
The optional complete local grid covers Linux Python 3.11/3.12/3.15 and
Windows/macOS Python 3.11/3.12. See [local CI](local-ci.md); historical
Subphase 6 qualification below retains its original six-configuration scope.

Subphase 6 benchmark tooling, persistence diagnostics and executable examples are
implemented. The revised completion protocol combines retained complete
100,000-judgment minimal/full execution evidence, bounded 64-request execution
allocation comparisons at 200 versus 5,000 responses, separate initialization
and complete-export measurements, genuine package compatibility and the final
six-configuration local grid. Further full-size timing repetitions, full-run
cProfile/tracemalloc and optional diagnostic/stress sweeps are not required.
Limited full-capture sample counts must remain explicit; no qualified throughput
distribution is inferred from them. The unreleased `0.1.0a3` version is not
evidence that acceptance has completed. The
[qualification record](milestone-2-subphase-6-verification.md) distinguishes
executed workloads, outstanding checks and later publication requirements.

## Milestone 3 - Assessment outputs, authentication and generative live adapters

**Phases 1–3 and Phase 4A implement provider-neutral contracts, explicit v2 mock
execution, credential diagnostics, and standalone offline evidence services.**
Phase 1 introduced `contract_version=2`, ordered schemas, strict validation and
contract-aware interpretation. Phase 2 activates these contracts through explicit
`schema_version: 2` run configurations, shared rendering/preview, immutable
request commitments and the existing durable offline mock lifecycle. Existing
v1 configurations, templates, mock payloads, manifests and normalized results
retain their historical identities. Referenced documents and CLI envelopes
remain independently versioned at 1.

RunSpec v2 adds `prompt.output_order` and `prompt.structured_output`. All three
rubric layouts and winner-only forced-choice pairwise output execute in one
assessment request per planned group. Zero-exemplar built-ins omit the empty
section; supplied exemplars remain complete, ordered and protected. The six
custom prompt snapshots are exact renderer fixtures. The mock selects text for
`auto`; explicit native enforcement fails preflight. Native translation, real
adapters, live authentication and durable usage/reasoning/order capture remain
later phases. Phase 4A supplies independently versioned strict evidence contracts,
bounded observable-order analysis, reported-usage extraction, reasoning retention
authorization and feature-scoped provenance; execution does not call them yet. Phase 3 adds the fixed seven-provider registry, offline
`credential_status()` and `auth status`, with repeated required-provider checks
in the existing version-1 envelope. No SDK construction, ADC discovery, provider
request, credential persistence or RunSpec authentication configuration is added.

Phase 2 extends the existing installed-CLI R lifecycle gate with actual v2
execution, durable export and R import; the original six gates and historical
fixtures remain. Development acceptance follows the risk table, including
applicable strict R gates and primary coverage when required. Full platform/R
qualification belongs to Level 4; implementation status does not substitute
for retained evidence of the required checks.

Continue through the following small, independently reviewable PRs; each PR
updates its tests and user documentation and passes applicable R acceptance.

1. **Output contracts and interpretation (Phase 1 implemented).** Generated
   provider-neutral JSON Schemas and local validators support `together`
   (default), `scores_first` and `explanations_first` without submission.
   Scores-only behavior, strict incompatible-setting preflight, trait-ID joins,
   complete-member validation and grouped sibling salvage are preserved.
   Future execution remains one assessment call per configured trait group.
   Normalization uses existing `RubricResult`; forced-choice `winner_id` alone
   retains normalized `tie: false` and historical explicit-false compatibility.
   Activation is limited to the explicit standalone Python contract boundary.
2. **Versioned configuration, templates and durable mock execution (Phase 2).** Extend the sandboxed renderer/output instructions
   for all layouts. Omit empty exemplar sections, allow custom templates without
   an exemplar placeholder when none are selected, and preserve exact inclusion
   and order when supplied. Ship the six editable/rendered examples in the
   [prompt example design](assessment-prompt-examples.md); no two-stage calls.
3. **Shared credentials and offline diagnostics (Phase 3, implemented).** Add the typed credential
   resolver reused by adapters; mandatory `auth status`, its Python API,
   versioned JSON response and `--require` checks. Status must be offline, reveal
   no credential values or identities and never claim validity. Unsupported or
   unknowable cloud identity states remain explicit. Use SDK authentication;
   no credentials in RunSpec, immutable evidence, logs or exports.
4. **Provider evidence and schema transport, in three independently reviewed PRs.**
   - **4A, implemented: evidence contracts and offline extraction.** Public evidence
     records start at version 1. Pure functions preserve reported usage and unknowns,
     inspect trustworthy original JSON property order with bounded safe parsing,
     decide reasoning retention authorization, and describe scoped provenance.
     No provider/SDK calls, evidence persistence, RunSpec activation, new export,
     native translation or execution/protocol change is included. Existing R
     exports and all seven strict gates remain unchanged and mandatory.
   - **4B, durable evidence integration.** Bind usage/order/reasoning to
     existing physical submission/observation identities before normalization;
     filter unauthorized reasoning before capture; extend receipts/recovery and
     append-only evidence revisions deliberately with genuine old-store tests.
     Safe metadata must survive minimal capture, reopening and idempotent replay.
     Preserve all unsuccessful submissions without grouped usage duplication.
   - **4C1, implemented: native projection foundations.** Standalone strict
     version-1 projections and transport decisions provide conservative offline
     OpenAI Responses/Chat translations, explicit local-only constraints, exact
     ordered bytes/hashes, general schema-limit tests and synthetic scoped
     selection. Historical durable text-only execution remains unchanged.
   - **4C2: multi-provider standalone translations.** Separate V2 contracts extend
     the reviewed pure projection boundary for Anthropic, Gemini Developer,
     Vertex, Together and local Ollama. Seven exact provider/route registrations
     preserve all OpenAI V1 identities and distinguish represented constraints,
     SDK retention, documented support and independent enforcement. Acceptance
     requires the exact-head evidence described below; implementation alone
     does not qualify a real model or activate durable execution.
   - **4C3, implemented offline: durable native selection and transport commitments.**
     Decisions and exact schema/format bytes are bound into preparation,
     native-specific prompts and recovery without rewriting historical selections
     or sealed runs. Real provider adapters remain deferred to Phase 5.
   Version affected schemas independently; never migrate or rewrite historical
   runs implicitly. Companion exports remain Phase 6 below.
5. **Generative adapters, one provider/endpoint family per PR.** Implement OpenAI
   Responses/Chat, Anthropic Messages, Gemini Developer, Vertex Gemini, Together
   and local Ollama through maintained SDKs where suitable. Use the shared
   credential resolver and schema/evidence infrastructure. Each PR supplies
   credential-free fixtures for request construction, native schema subset,
   fallback, parsing, errors, usage, optional explanations/reasoning and supported
   generation, tier/cache controls. Preserve omitted generation values; reject
   known incompatibilities before submission. Implement model discovery and
   provider-specific `auth verify` only where documented suitable protected
   non-generative operations exist; unsupported mechanisms remain explicit.
   Unknown-model pass-through does not establish support.
   **5A, merged with retained offline qualification and accepted exact-model live scope:**
   production OpenAI Responses/Chat use additive actual-body transport records,
   SDK 3.42.1 byte verification, shared credentials, bounded zero-retry calls,
   durable assessment/evidence/recovery and explicit non-generative diagnostics.
   The repository `scripts/qualify_openai.py` harness prepares an immutable eight-call
   synthetic text/native matrix offline. Its dedicated executor requires explicit
   plan-digest/source-commit billable consent and shares one durable budget ledger;
   its grants are unavailable to ordinary production run/resume. Reporting is read-only.
   The correction adds protected assessment-component diagnostics and read-only
   inspection without changing normalized exports or repairing invalid judgments.
   New version-2 plans bind fresh physical identities to their source; accepted,
   positively terminal invalid assessments may advance within the fixed matrix,
   while uncertainty stops execution. Historical plans/evidence remain immutable
   and reportable. The corrected head requires all existing offline/R/hosted gates
   and a separately reviewed new live plan; no previous live approval transfers.
   This advances only the narrowly scoped OpenAI qualification harness from Phase 7;
   general `providers smoke`, companion exports and other providers remain deferred.
   The historical Phase 5A merge required its recorded complete offline/platform/R
   campaign and independently reviewed live evidence. New changes follow the
   risk table while retaining the affected tests and separate live boundaries.
   The final acceptance of PR #24 records eight separately authorized valid calls
   on `gpt-4.1-mini-2025-04-14` at source `b300a3e5f7fbd59d6ca2d3761d79a5660b9c2633`.
   Earlier pending statements are historical; this does not grant Anthropic consent.
   **Vertex authentication follow-up (required for the Vertex adapter PR):**
   support explicitly selected Google Cloud authorization API keys alongside
   ADC wherever the exact Agent Platform/Vertex endpoint and SDK route qualify.
   Keep Vertex credentials separate from Gemini Developer API keys; a user-held
   `vertex` keyring entry does not make a credential available to JudgmentLLM.
   Define a distinct Vertex key source and mode, with deliberate versioned
   registry/status changes; never silently read Gemini's `GOOGLE_API_KEY` or
   replace/fall back from ADC. Verify the pinned SDK constructor/transport,
   supported endpoints, service-account binding, API restrictions, IAM and
   sanitized failures with synthetic offline fixtures and explicitly authorized
   live qualification. No key material in manifests, evidence, logs or exports.
6. **Companion exports and R acceptance.** Add streaming immutable `usage export`
   and authorized `reasoning export`, corresponding shared Python services,
   canonical JSONL/CSV and R-compatible views, consistent result/evidence cuts
   and result-to-evidence bridges. Verify all-attempt joins and aggregation
   without multiplying grouped usage through actual offline Python/CLI/R tests.
7. **Live diagnostics and qualification.** Deliver `providers smoke` with explicit model,
   endpoint and billable-call authorization, conservative enforced request/output
   controls and nonsecret feature-scoped qualification records. Test the command
   orchestration offline. Live runs remain separate and never run implicitly.

**Acceptance:** Deterministic offline tests cover all three layouts, scores only,
independent/grouped traits, ID/order mismatches, duplicates, unknown/malformed
members, category validity, complete explanations, historical outputs and valid
sibling salvage. Template/schema tests preserve protected content and optional
exemplar behavior, verify generated instructions and every provider translation,
and distinguish requested visible order from actually verified serialization.
Native schema support must not be silently weakened. Every generative adapter
passes the shared provider contract suite with synthetic credentials/fixtures.

Authentication tests forbid network access during status, cover blank/missing/
configured/unknown/unsupported mechanisms, Ollama's ordinary local no-auth case,
multiple required providers, JSON/exit codes, sanitized errors and consistency
with execution credential resolution. Assert no secret leakage through stdout,
stderr, artifacts, manifests, exports or qualification records. Verification
outcomes distinguish rejection, permission, network/service, rate limits and
inconclusive evidence; successful authentication does not qualify a model.

Usage/reasoning tests cover minimal/full capture, partial or missing usage,
provider-specific cache/reasoning semantics, grouped calls without duplication,
failed attempts and retries, explicit reasoning authorization and immutable
observation links. Assessment explanations remain separate from provider-exposed
reasoning summaries and raw evidence.

Required offline Python/CLI-to-R fixtures consume actual normalized generative
adapter outputs and companion usage/evidence exports, preserve character IDs,
all attempts, original/presented orientation, full probabilities/mappings and
missing values, and demonstrate joins without multiplying request usage.
Extend rather than replace the seven existing strict R/jsonlite gates. Missing
Rscript/jsonlite or failed assertions fail applicable required acceptance;
ordinary CI remains offline and credential-free.

Each supported generative provider has an opt-in live smoke workflow exercising
synthetic rubric and forced-choice requests, normalization, reported usage,
native structured output where supported, requested reasoning when available,
exact scope provenance and practical export/R consistency. An unexecuted plan,
SDK installation, configured credential or successful `auth verify` establishes
no `live_qualified` status. Record `discovered`, `implemented`, `fixture_tested`
and `live_qualified` separately for the tested endpoint/model/features. Do not
conduct paid calls as part of this design task.

## Milestone 4 - Native decision/score adapters

**Merged production adapters.** PR C (#64) added [OpenAI Decisions](openai-decisions.md)
and filtered replay. PR D (#65) added [TypeSafe Jev](typesafe-decisions.md) with
durable context/body rejection diagnostics. PR #66 added the Jev score precision
correction, followed by a passing bounded multilevel live check. PR E (#67)
added [Gemini Developer Decisions](gemini-decisions.md) and the 3.5.0 Google SDK
migration, with separate Developer and Vertex offline parity. The dated,
endpoint-specific live results cover the recorded cases. [Live evidence](../README.md#native-decisions)

**PR F installed closeout.** Compare the three providers' single-question Python
runs with grouped installed CLI runs. The synthetic fixtures cover twelve traits
and SCHED1's four presentations, max-two splitting, logical and physical
provenance, and shared-input bytes. Exercise selected existing filtered recovery
and strict R consumers with the candidate wheel and locked provider extras.
Freeze the candidate for independent code review before exact-source Level 3
local and protected-base hosted acceptance. Reuse the existing live evidence.

**PR B implementation:** [V4 shared preparation and durable named-member lifecycle](decisions-lifecycle.md)
is implemented with synthetic-only transport, exact historical dispatch and the
reviewed schema-3 marker/refusal exception. The automatic Level 3 plan retains
exact-source Linux/Python 3.11 historical coverage (90% combined), all seven
strict R gates, selected resources and packages, and exact-head hosted ordinary
and serial functional evidence.


**Approved scope change:** [Issue #61](https://github.com/shmercer/judgmentllm/issues/61)
supersedes the earlier OpenAI/Jev-only milestone and universal 2–10-level
acceptance wording. Implement **OpenAI Decisions, TypeSafe AI Jev, then Gemini
Decisions**, with required shared-input multi-judgment requests. Prioritize this
work after accepted PR #60; Together/Ollama generative live-runner completion
remains committed but moves to a lower-priority workstream. Historical M3
implementation/qualification records are unchanged.

The [native Decisions design](native-decisions-design.md) defines the typed
immutable grouping proposal, single-question baseline, eligibility/splitting,
logical/physical/named-question crosswalk, atomic partial outcomes, physical
accounting, recovery/retry ancestry, version compatibility and exact acceptance
fixture cases. PR A documents proposals; it activates no configuration or adapter.
Material recommendations D1–D4 require independent high-reasoning review before B.

| PR | Independently reviewable deliverable |
|---|---|
| A | Architecture/contracts, typed grouping design, decision ledger, provider evidence, Google SDK compatibility plan and alpha deferral. No executable schema or dependency change. |
| B | Provider-neutral preparation, explicit pair-presentation membership, deterministic grouping/splitting, durable named-member outcomes, acknowledgment/crosswalk versions, once-per-physical usage, retry/crash recovery and shared synthetic/R fixtures. |
| C | Official OpenAI Decisions SDK mapping, 1–400 question cap, score/choice semantics, exact model/cache controls and independent offline SDK/lifecycle/R acceptance. |
| D | Official `typesafe-sdk` System One mapping and distributions; no invented hard question cap; independently verify context/body/cache constraints and offline SDK/lifecycle/R acceptance. |
| E | Native Gemini Developer v1beta Decisions, 1–1,000 keys, endpoint-specific limits and controls, plus pinned `google-genai[httpx]==3.5.0` with Developer/Vertex wire parity. Preserve prior live scope and use original pins for historical reconstruction. |
| F | Cross-provider installed Python/CLI/R parity, selected partial and restart checks, and synthetic request and shared-input byte counts. Retain the existing scoped live records. |

Each native builder keeps shared essay/presented-pair evidence separate from
complete question-specific rubrics/criteria/examples. Preserve all logical IDs,
probability vectors, nonuniform mapped means, raw zero-based expected indices,
actual selected labels, derived modes, confidence and original/presented CJ
orientation. Distinct reversals/repetitions never combine. Record physical usage
and cost once, preserve null/unknown evidence, and reject inapplicable generation,
explanation, tier/cache and batch intents before credentials/submission.

**Acceptance:** The design's fixture table requires 1/2/12-trait/13-criterion,
vendor cap/cap+1 and user-maximum splits, context/body boundaries, incompatible
controls, malformed/missing/duplicate answers, complete probability/legend maps,
stable keys/order/commitments, partial-member atomicity, fresh-process crash/retry
recovery and actual R round-trip for **each of the three providers**. OpenAI/Jev
11-level rejection is separate from Gemini's documented 2–255-level range; the
neutral category schema keeps no universal ten-level cap. Synthetic parity and
request/byte reductions establish no empirical scoring equivalence or live
support. Preserve historical stores/receipts with explicit version dispatch.
Use the current automatic risk plan, local strict R where applicable and separate
protected-base hosted evidence; no automatic Level4/full local grid campaign.

## First PyPI alpha - parallel release-readiness workstream

**Sequence and scope:** The earlier pre-M5 release target is superseded by Issue
#61. Track the full [alpha checklist](alpha-release-readiness.md), with preparation
allowed now and publication deferred to an explicit **post-M5 go/no-go**. That
review must record the required native-batch/managed bulk-live threshold and
whether to retain or explicitly revise the intended all-provider qualification
criterion, including Together/Ollama and the new Gemini Decisions family. Until
then the criterion remains; no M3/M4/M5 completion automatically publishes.
An existing `0.1.0aN` version or passing fixture is not an accepted public alpha.

- **Understandable entry points:** Reorganize the README/PyPI long description
  around what can actually be done; include a "Start here" hub, no-cost
  synthetic first run, install-by-pip guidance, complete beginner rubric and
  pairwise tutorials, annotated outputs and troubleshooting. Keep technical
  contract notes and milestone histories available separately.
- **Complete real-provider onboarding:** Provide an accurate dated matrix and
  practical instructions for credentials, extras, endpoint/model selection,
  authorized billable operations, local Ollama, Vertex versus Gemini Developer,
  native Decisions/Jev limitations, usage/cost uncertainty and privacy.
  Mark offline mocks versus implemented and specifically live-qualified
  features; do not imply batch or unsupported feature parity.
- **Usable installed package:** Verify wheel and sdist installs *outside the
  checkout* on supported OS/Python configurations. Check optional dependency
  isolation, package resources, CLI help/errors, public Python examples,
  metadata/typing/license, filenames/links and complete synthetic walkthroughs.
- **Safe publishing:** Prepare guarded GitHub Actions Trusted Publishing
  (production disabled until explicitly approved), version/tag/metadata
  consistency, build-once artifact verification, TestPyPI or controlled
  dry-run checks, PEP 440 alpha version policy, SHA-256/provenance, release
  notes, name availability and post-upload installation verification.
- **No weakened gates:** Preserve branch-aware coverage, exact-head hosted/local
  verification, existing resource requirements where applicable, R/jsonlite
  checks, historical-store compatibility, sanitized evidence and manual,
  opt-in synthetic live qualification for every intended endpoint family.

**Alpha acceptance:** A reviewer unfamiliar with the codebase can follow the
published installation and first-run guides without a source checkout or
custom Python code. Each advertised provider/endpoint has documented,
nonsecret, dated live evidence for the required rubric/pairwise workflows
within its actual capabilities; required synthetic offline CI and R contracts
still pass. A human approves the *specific* verified release artifacts before
production upload. The exact criteria, documentation map, phased PR sequence,
and release go/no-go evidence are in
[alpha-release readiness](alpha-release-readiness.md).

## Milestone 5 - Native batches, managed bulk-live and caching

Begin after PR F acceptance. Alpha remains a separate post-M5 decision.

PR4 adds [Anthropic Messages Batch](native-batch.md#anthropic-messages-batch-m5-pr4)
with direct sealed create, bounded single-source replay and durable private HTTP
diagnostics. Public sends stay disabled. Independent review and protected Level 3
qualification apply to the frozen candidate. The five historical coverage pins
remain part of baseline comparison. Adopt a reconciled declaration variant only
where the frozen candidate requires it, then replan against the adopted policy.

PR3 adds only the [OpenAI generative Batch route scopes](native-batch.md#openai-generative-batch-m5-pr3), with exact SDK/wire checks, screened file size/EOF and durable fair ready-source collection. This is offline implementation; independent review, exact-source Level 3 acceptance, a key-safe runner and explicit live authorization remain separate gates.

PR2 implements the [provider-neutral native-batch core](native-batch.md) with
schema 4/manifest 12 and an offline public mock consumer only. Its contract-first
matrix, sticky-stop/late-cancel amendment and seventh R-driven installed CLI gate
are binding. Real route encoding, idempotency capabilities, SDK/transport
qualification and paid tests belong to PR3+. Freeze for independent code review
before final Level 3 qualification and retain all seven local R gates. PR2 used a
180-second wrapper deadline. See the [current installed gate deadline](r-interoperability.md#subphase-5-installed-cli-lifecycle-acceptance).
Cache stays OFF with no registry promotion.

- Add native batch adapters only for supported endpoints: OpenAI generative, Anthropic, Gemini Developer `generateContent`, Vertex Gemini and Together (subject to live qualification). Gemini Decisions is a separate Developer endpoint with no native Batch support; do not inherit the generative route's capability.
- Implement deterministic splitting, upload, durable submission ID registry, cancel/status/collect, partial outputs, reordered results and safe resumption.
- Deliver managed bulk-live for every implemented live provider, including OpenAI Decisions, Jev and Gemini Decisions; retain Ollama/Together completion in their deferred workstream. Multi-question packing is orthogonal to asynchronous batching and does not imply batch prices/latency.
- Preserve Issue #56's default `off`, historical-only `auto` and separately gated `explicit` cache intent with exact endpoint availability and reported usage. Gemini Decisions supports no context caching, Flex or Priority; no generic generative control transfer.
- Issue #57 adds offline compilation and advisory preview for the exact OpenAI explicit-cache candidate. Managed bulk-live from PR #69 continues to use its existing cache policy. Explicit-cache submission and any future batch combination require separate qualification. [Candidate scope](prompt-caching.md)
- Extend applicable authentication, generated output contracts, optional reasoning, request-level usage and qualification provenance to managed bulk-live and native batch. Preserve observation identities and all attempts, handle reordered/multiple observations without double counting usage, and retain journaled intent/reconciliation before retry. Never infer live feature support establishes native-batch support.
- Preserve generation parameter parity across live, managed bulk-live and native batch. Use the same validated run configuration and adapter mappings; report unsupported mode-specific combinations before submission and retain requested values in manifests, prepared payloads and recovery checks.
- Verify R-driven CLI submission/status/resumption/collection/export across separate processes using offline native-batch and managed bulk-live mocks. Retain durable IDs and artifacts across restarts, including partial collections, reordered outputs, repeated attempts, errors, and provider provenance.

**Acceptance:** Reproduce interruption/partial/duplicate-result fixture scenarios for every provider; no silent fallback across tiers/models; no fabricated cache savings; native-batch unsupported endpoints fail before network. Required R CLI tests complete submit/status/resume/collect/export workflows after process restarts against deterministic mocks, preserving original run/task/pair/request/attempt identities, partial/error records, original/presented probabilities, missing fields, and provenance in audit exports. Collection must not silently deduplicate audit attempts or reinterpret unfinished work as a winner. For actual provider batch acceptance, require manual paid qualifications.

Paired live/batch payload fixtures verify identical requested generation values
and omission semantics, including after recovery and collection.

### PR #76 historical V12 inspection follow-up

Review `01a2155c-e0a5-7f83-b274-0fd2d07537ab` scopes this future change to
sealed schema-4, full-capture V12 mock Batch stores with producer-normal POSIX
path spelling on Windows.

- Opt in at run and Batch inspection and named-audit reopen, including both run
  IDs and run-directory paths. Project only `input.path` and `pairs.path` after
  checking the typed native spellings. Require whole-document canonical byte
  equality and the existing object, seal, marker, identity and package checks.
  Use a separate pairwise fixture to verify a valid `pairs.path` and reject a
  changed leaf, alongside the genuine PR2 archive.
- Check strict manifest encoding by ID and by directory before `stop_batch`
  acquires ownership and before `export_run_results` publishes results. Use the
  strict path for remote cancellation, frozen-snapshot resume and new audit
  publication.
- Reopen a named audit through `ReadOnlyRepository`. Match the cut's source
  manifest hash to the database seal, recompute the bundle ID from the cut, and
  verify the registered bundle object and every companion. Take the immutability
  baseline before the first public read.
- Freeze the final bytes of the affected pinned files, including the reviewed
  `native_batch.py` rethrow removal. Submit all replacement SHA-256s, historical
  identities and complete parser exclusion deltas in one independently reviewed
  protected update before qualification.

## Milestone 6 - Catalog, R bridge, docs and prerelease qualification

This milestone **extends** beginner documentation, live qualifications and the
publishing foundation. Issue #61 defers the first alpha to a post-M5 go/no-go;
M6's generated catalog/thin `rubricLLM` wrapper and M7's FastAPI are not silently
added as release prerequisites. The go/no-go records the actual supported scope.
See [alpha-release readiness](alpha-release-readiness.md).

- Implement generated `models.json` and `docs/model-support.md` with dated sources/qualifications; GitHub Action opens reviewable PR for catalog changes.
- Deliver a functional thin `rubricLLM` R package (provisional name) around the versioned CLI control contract using `processx`, with documented executable/virtual-environment discovery and configuration. Reuse Python services; do not implement a second scoring, normalization, or persistence engine in R.
- Expose the implemented validation, planning, prompt preview, rubric scoring, pairwise judging, run/status/resume, batch submission/status/collection/cancellation, and result-export operations through that wrapper. Provide installation and first-run documentation with actual synthetic end-to-end examples and clear diagnostics for missing executables/environments.
- Expose implemented `auth status`/`auth verify`, output-order controls, usage exports, authorized reasoning evidence and scoped qualification information through the same CLI contracts. Do not introduce R-side credential storage, authentication resolution, assessment logic or provider execution. Offline diagnostics remain offline when invoked from R.
- Supply generation controls through the same RunSpec used by Python and CLI. Test wrapper serialization of absent and explicit values, capability diagnostics and frozen-generation resume compatibility; do not add R-side provider defaults or arbitrary request bodies.
- Verify the actual `pairwiseLLM` source/version in required R integration tests. Demonstrate explicit successful-attempt selection, binary winner preparation for `build_bt_data()`, supported `object1`/`object2`/numeric-`result` workflows including deliberate tie handling, and rubric/probability import. Keep JudgmentLLM's audit IDs/provenance authoritative when conversion helpers generate their own occurrence IDs or timestamps.
- Evaluate `reticulate` as an optional secondary enhancement, implementing it only when justified by a demonstrated need; CLI/`processx` operation must not depend on `reticulate`, a resident Python process, or HTTP.
- Maintain and extend alpha install/authentication/cost/privacy/resumption/exemplar/score documentation to new batch, R wrapper and catalog workflows, with the same beginner/technical separation.
- Extend recorded Milestone 3/4 single-run live qualification to new batch and R-facing features using authorized, limited-budget fixtures and an exact-scope verification record.
- Maintain PyPI Trusted Publishing preparation, distribution checks, PEP 440 version/tag and release maintenance; publication remains a separate explicit post-M5 decision, not a side effect of this milestone.

**Acceptance:** Users can install the thin `rubricLLM` package and complete documented first-run validation, preview, rubric, pairwise, status/resume, batch, and export workflows through `processx` against installed JudgmentLLM and offline mocks, without writing custom templates. Executable/environment discovery and documented control JSON/stdout/stderr/exit behavior are tested. Actual `pairwiseLLM` integration is installed, version-recorded, and exercised end to end in required R CI; ties, failures, repeated judgments, multiple attempts, leading-zero IDs, score kinds, full probabilities, and generated-versus-original provenance remain explicit. The published catalog distinguishes discovered/implemented/fixture-tested/live-qualified; Python, CLI and R workflows produce compatible normalized synthetic results; all CI passes; live qualifications remain separately opt-in and report exact version/date and costs.

## Milestone 7 - Local FastAPI interface (committed, late-stage)

**Sequence:** Start only after Milestones 0-6 establish stable Python/CLI contracts, the durable execution engine, and provider integration. Deliver this milestone before considering the planned full feature set complete. Keep HTTP support out of the required core installation; do not block earlier library/CLI prereleases on this work.

- Add an optional `judgmentllm[api]` extra providing FastAPI and a minimal ASGI server dependency. Expose `judgmentllm serve` with a default listener of `127.0.0.1` and a configurable local port; the core CLI and Python library must continue to work without FastAPI installed.
- Implement the versioned, locally bound endpoints defined in [`http-api-spec.md`](http-api-spec.md): health, validation, planning, run submission, status, resumption, batch collection/cancellation, and results retrieval/export.
- Reuse the **same** Pydantic run schemas, validation, execution services, SQLite registry, error categories, and normalized outputs as Python and CLI. Do not build a second scoring engine or new provider-specific logic for HTTP.
- Return a run ID promptly when submitting a potentially long operation; manage it outside the request lifecycle. Status polling, server restart, and resumption must preserve durable state and must not silently duplicate remote provider submissions.
- Keep this version **local, single-user and unauthenticated**: loopback interface only; refuse non-loopback binding; no permissive CORS, and validate Host/Origin and JSON content types to limit untrusted browser access. Do not add user accounts, a web UI, public network deployment, or multi-user scheduling.
- Document local startup/shutdown, example HTTP clients, limits of unauthenticated local services, troubleshooting, privacy/retention implications, and the difference between HTTP requests and provider-native Batch jobs.
- Add deterministic offline API tests using synthetic assessments and mock provider adapters, including invalid inputs, unsupported capabilities, malformed requests, cancellation, persistence, interrupted work, and JSON schema parity.
- Extend the interoperability fixtures to compare normalized results and exports across Python, CLI, HTTP, and R clients backed by the same services. R's normal CLI route must continue to work without HTTP; optional R HTTP use must preserve the same identifiers, distributions, outcomes, and missing-value semantics.

**Acceptance:** Installing the core package does not require FastAPI; installing `judgmentllm[api]` enables `judgmentllm serve` on loopback. An HTTP client can validate, plan, submit, poll, resume, collect, and export a synthetic run, with outputs matching the Python/CLI contracts. Required synthetic parity fixtures verify Python/CLI/HTTP/R results and derived exports through shared services, including failures, attempts, orientation, score kinds, probabilities, IDs, and provenance. Tests verify non-blocking submission, restart-safe state, no accidental double submissions, safe error responses with no secret leakage, and rejection of non-loopback binding. Offline CI passes without cloud credentials or billable calls. Internet-facing or multi-user use remains explicitly unsupported until separately designed and security-reviewed.

## Cross-language interoperability acceptance gate

Every relevant milestone that changes assessment schemas, normalized results, data exports, execution/shared services, or CLI interfaces must preserve the established Python-to-R contracts. The required baseline is the Milestone 1 Python-generated pairwise/rubric export smoke test in base R plus `jsonlite`, running in required local validation on Linux/Python 3.11. All actual R checks, including the installed-CLI gate and pytest R consumers, run locally only; hosted CI explicitly defers them. Missing local evidence cannot be replaced by a hosted pass. This execution-location policy supersedes earlier hosted-R requirements; historical qualification records remain unchanged. The baseline remains required even before later R wrapper or execution features exist. Add stage-specific execution, adapter, batch, wrapper, and HTTP checks in their assigned milestones; mandatory actual `pairwiseLLM` integration begins in Milestone 6.

Applicable deterministic, synthetic, offline, credential-free local fixtures must verify:

- Response/item/trait/pair/task/request/run/attempt identifiers, leading-zero character IDs, source/repetition/reversal metadata, order, and original versus presented positions.
- Observed winners, explicitly permitted ties, unsuccessful/partial records, repeated judgments, and every attempt without silent selection or deduplication. Analysis datasets require explicit attempt/outcome selection and remain distinct from audit exports.
- Original-orientation and presented-orientation choice probabilities, complete ordinal distributions, nonuniform numeric mappings, provider expected indices, and separate provider-selected category, modal category, and probability-weighted mean.
- Categorical assignments versus expected-score kinds, unrounded numeric scores, documented missing values, and complete available provider/model/execution/audit provenance.
- Requested generation provenance and omission semantics where applicable, kept distinct from capability evidence; changing generation settings cannot silently resume an existing frozen run.

The relevant R interoperability checks must actually consume Python-generated outputs. Missing required R/`jsonlite` dependencies, failed tests, or silent skips do not satisfy acceptance. A milestone cannot be accepted while an applicable required interoperability check fails. No R runtime or package becomes a compulsory dependency of the Python core; optional live provider qualification remains separate from required offline CI.

## Always-required review checklist

Apply stage-specific questions where relevant; the required baseline for the established export contracts applies to every milestone.

- What public contracts were changed? Does documentation and migration guidance match?
- Are provider request builders, adapters and parsers isolated and independently tested?
- Are tests offline by default, deterministic and non-billable?
- Are original inputs, IDs, probabilities, failures and cost/caching evidence preserved?
- Can the run be interrupted at each critical transition without losing data or double billing?
- Are provider credentials and student text absent from committed files and CI logs?
- Are unsupported combinations rejected before network calls?
- Does this milestone change an R-facing contract?
- Were actual Python-generated outputs tested in R?
- Are IDs, ordering, scores, probabilities, attempts, and provenance preserved?
- Does the required R interoperability CI check pass?
- Are any new R interoperability requirements or limitations documented?
- Do installed-package README, beginner guidance, examples and `--help` accurately reflect the features implemented in this PR, including mock/live and billable boundaries?
- Does the change affect alpha release scope, optional extras, provider qualification evidence or compatibility/version requirements recorded in [alpha-release readiness](alpha-release-readiness.md)?

### Phase 4B acceptance evidence

Durable integration adds schema-2 evidence storage and separate version-1 receipts
without migrating historical stores or changing assessment/R exports. Execution
and recovery tests must pass under the applicable risk-based acceptance level,
including strict R and primary coverage for shared durable behavior. Qualification records remain
outside Dropbox and identify the exact commit; no live requests/authentication
operations are part of these gates. This records the Phase 4B boundary; the
standalone Phase 4C1 foundation is described below, with 4C2/4C3 deferred.


### Phase 4C1 acceptance boundary

Development qualification follows the risk table, preserving applicable strict
R/jsonlite, primary coverage and genuine historical compatibility. Comprehensive
platform/resource campaigns remain required at Level 4. No gate, timeout, resource limit or historical fixture is weakened.
Native projection/selection fixtures are credential-free and network-free;
no live-provider operation or real-model qualification is part of acceptance.
Exact-head reports are retained outside synchronized folders, separate from
implementation status. The development PR stays open and unmerged for review.


### Phase 4C2 acceptance boundary

V2 adds seven standalone reviewed schema mechanisms and separate projection and
selection entry points. All OpenAI V1 code, 24 projection fixtures and historical
serialization identities remain unchanged. The new corpus contains 112 exact
projection records, 112 frozen positive synthetic native decisions, 64 default
Google text decisions and six tiny Google converter baselines. Guarded probes
cover all 112 assessment schemas without clients, credentials or provider calls.
Together prompt repetition remains documented guidance for 4C3.

Represented schema constraints, SDK retention, documented serving support and
independently verified enforcement remain distinct; no real-model enforcement
or live qualification is established. Complete local validation is mandatory.
Unknown or incompatible capabilities follow the strict native/auto/text policy.

Implementation acceptance requires the provider/privacy/historical tests and
verification selected by the risk table. Shared authority changes are high risk;
independent adapter work is normally moderate risk. SDK
probes are mandatory in qualification even when core-only developer environments
lack optional SDK extras. Keep the 90% branch-coverage gate only on Linux/3.11,
other lanes without coverage, all existing memory/deadline limits, and genuine
alpha2/alpha3 compatibility. Retained external reports establish qualification;
this source document does not claim an unexecuted gate passed.

Phase 4C3 owns immutable native prompts, preparation, transport commitments and
recovery. Real adapters, Vertex ADC/authorization-key integration, companion
exports and live qualification remain deferred. No historical run is migrated
or rewritten, and normal execution remains text-only.


### Phase 4C3 implementation and acceptance boundary

The additive implementation connects RunSpec/manifest/output/renderer/prepared
request 3 and transport commitment 1 through existing bounded preparation,
append-only artifacts, execution and recovery. Each first physical request is
selected, projected, rendered and payload-committed before sealing. Reopening
verifies the original selection and exact bytes; grouped retries inherit the
original family and route with fresh subset-specific commitments. Historical
V1/V2 serializations, identities, fixtures and lifecycle behavior remain frozen.

The **offline implementation is complete**. Exact-head local and hosted acceptance
records are maintained separately in the external qualification ledger;
implementation status does not establish milestone or real-provider acceptance.
Required acceptance retains all nine synthetic routes, native/auto/text
and strict capability matrices, full/minimal integrity/privacy/recovery, genuine
alpha2/alpha3 compatibility, native Python-to-R checks, primary branch-aware
coverage at least 90% when required, mandatory SDK probes and the platform/resource
checks selected by the risk policy at the final head.
The hosted job ceiling is 50 minutes following the explicit Phase 4C3 review
request. All resource limits, the native 90-second child deadline and existing
180-second fixture deadlines remain unchanged.

Keep qualification evidence outside Dropbox and preserve failed attempts. The
standalone historical fixture corpus must remain byte-identical. Production
catalogs gain no real-model acceptance, and ordinary provider dispatch remains
unimplemented. Phase 5 begins only in a separate task: endpoint-owned complete
payload builders, credential boundary integration and independent serving
qualification; companion exports, caching, batches and R wrappers remain at their
assigned phases. Phase 4C3 does not complete all of Milestone 3.


## Milestone 3 Phase 5B implementation and review boundary

Anthropic Messages production execution now uses separate versioned authenticated
transport authority, manifest5/request5/output5/receipt3, the pinned2.3.0 async SDK,
and API2026-10-21. It reuses existing preparation, bounded scheduling, persistence,
diagnostics, normalized outputs and R acceptance. Historical and OpenAI contract
identities remain unchanged. The [user guide](anthropic.md) defines exact scope.

Offline acceptance extends the actual-SDK byte/security/cancellation/recovery
matrix and existing required execution R gate. New development changes follow
the risk table; shared execution/authority changes retain high-risk acceptance. New Messages resource cases
use existing deadlines and limits. No workflow scheduling or allocation changes
are part of Phase5B. Changed/new source uses the change-aware coverage policy; baseline entries are
reconciled individually at reviewed checkpoints. Unchanged modules retain exact
covered sets and overall historical ratios remain blocking.

The independently reviewable proposal contains exactly four short synthetic cases
for one Messages endpoint, exact model/source/plan commitments, at most512 output
tokens per call, and body-derived estimated input allowances initially8192 each.
At reviewed $3/$15 rates this estimates $0.129024 total, with proposed $0.15
estimated authorization ceiling; neither is a provider-enforced monetary cap.
No credential retrieval, discovery, token-count, generation, live qualification,
registry promotion, merge, publication or Phase6 exports occur in this workstream.
The external verification report and open PR identify final source-bound results
and the immutable unexecuted plan.


## Milestone 3 Phase 5C implementation and review boundary

Gemini Developer uses google-genai 2.34.0 / v1beta `models.generate_content` with
independent manifest6/output6/request6/transport4/diagnostic3 identities. The shared
engine, persistence, normalization and export contracts are reused. Historical
Google projections, SDK lock, OpenAI/Anthropic/synthetic source identities and
normalized result version1 remain unchanged. No Vertex or Interactions route is
implemented. The initial registry was empty; the
[live acceptance follow-up](gemini-live-qualification-acceptance.md) adds only the
two independently demonstrated native feature sets for one exact model.

Implemented mappings and synthetic SDK tests cover text/native/auto, independent
and grouped ordinal rubrics, all explanation layouts, protected templates and
exemplars, pairwise wins and supported ties, sparse generation, strict response
completion, usage classes and conservative recovery. Exact outgoing bytes are
verified at synthetic HTTP interception, including both Google schema mechanisms.
The SDK's default automatic continuation is explicitly disabled, as are function
calling and retries; a second forwarding within one invocation is rejected.
Credentials use the shared GOOGLE_API_KEY-before-GEMINI_API_KEY policy and cannot
select Vertex, ADC, ambient endpoint/proxy/debug recording or redirects.

The existing strict execution R gate adds Python-generated Gemini outputs and
physical usage/diagnostic joins without changing export columns or adding Phase6
APIs. Actual acceptance is recorded against the final PR head under the
[risk policy](ci-optimization.md). Shared dispatch/authentication/evidence/schema
additions make this Level3; the automatic protected-base plan must decide the
complete lanes, seven strict Linux R gates, coverage and affected package/resource
checks. No seven-lane local campaign or duplicate full coverage campaign is required.

The [Gemini guide](gemini.md) includes runnable synthetic inputs and a four-case
source-bound live proposal for candidate gemini-3.1-flash-lite. Planning/reporting
are credential-free; native proposal preparation grants no execution authority.
The initial harness provided only planning/reporting. The executor follow-up below
added source-bound enforcement with separate exact-plan/source billable-call and
assessment-capture authorization. Implementation alone established no live model
qualification or publication authority.


## Phase 5C qualification executor follow-up

The repository-only Gemini executor adapts the Anthropic one-shot consumption and
terminal-evidence controls, with separate Gemini authority and authorization
records. It preserves immutable plan version 1 and historical provider evidence.
Only exact plan/source consent plus billable and full synthetic capture consent
can authorize its four original requests. Exact `modelVersion` equality, strict
canonical validity and intact retained evidence are required for qualification.
The $0.02 estimate is not a provider-enforced cap. See the
[Gemini execution guide](gemini.md#unexecuted-live-qualification-proposal).
Executor implementation acceptance was Level 3 and offline; a fresh merged-source
plan and independent live authorization were required before the later execution.
At that executor-only stage, normalized exports, seven strict R gates and the empty
production native registry were preserved. No provider calls or publication were
authorized by that follow-up.

## Phase 5C live qualification acceptance and promotion

On 2026-11-10, independent read-only verification from original source
`a77e700f550e68b382c1734d270b8bfa9eb8b181` accepted the four separately authorized
text/native rubric/pairwise cases. The [acceptance record](gemini-live-qualification-acceptance.md)
retains plan/report/component digests, usage unknowns and compatibility limits.
One reviewed `gemini-3.1-flash-lite` / SDK2.34.0 / v1beta profile promotes only
`rubric_scores` and `pairwise_forced_choice` through `response_json_schema`.
Grouped traits, explanations, ordering variants, ties, other mechanisms/models,
Vertex, batch/bulk and broader generation/reasoning remain unqualified.

Existing authority digests remain source-bound: affected historical evidence and
frozen runs require their original source checkout; commitments are not migrated.
Plan/report version1 and normalized exports remain unchanged. This Level3 change
requires exact-head protected-base CI acceptance, primary coverage, representative
Windows/macOS and all seven strict Linux R gates. No new live execution,
credentials/keyring access, evidence rewrite or publication belongs to promotion.


## Milestone 3 Phase 5D1: Vertex production implementation

The [Vertex guide](vertex.md) documents google-genai 2.34.0,
`models.generate_content` and the unchanged registered `v1beta1` contract.
Explicit ADC and separate `JUDGMENTLLM_VERTEX_API_KEY` modes share the offline
resolver but never fall back. ADC discovery/refresh occurs only during explicit
execution. Status remains offline; key/mode status uses additive version 2 while
historical five-field ADC records and CLI envelope 1 remain unchanged.

Vertex manifest7/output7/request7/transport5/diagnostic4 are independent of
Gemini Developer. Route commitments bind mode/project/location/host without
retaining project or credential strings. Exact SDK bytes, strict assessment,
privacy, usage, cancellation and recovery reuse the provider-neutral engine;
normalized JSONL/CSV/R contracts and all historical identities remain unchanged.
The two existing V2 native mechanisms have independent physical-byte fixtures.
The Vertex production qualification registry remains empty; explicit native fails,
nonstrict auto chooses text and strict unknown fails. No Developer qualification
can establish Vertex support. Unknown model IDs remain open subject to validation.

Single-run implementation is offline-qualified only. Thinking controls, tier,
explicit caching, Express Mode, batch/bulk and non-generative eligibility checks
remain unavailable or deferred. Current documentation's exact-model ignored
sampling settings are rejected before forwarding. The [unexecuted proposal](vertex-live-qualification-proposal.md)
remains deferred for missing setup/model eligibility, with no executable model
scope, physical requests, rates, consent or executor. This Level3 change requires
protected-base exact-head CI acceptance, primary coverage, representative
Windows/macOS, all seven strict Linux R/jsonlite gates and affected security,
credential, recovery and cross-provider regressions. No live requests,
credential/keyring access, capability promotion or publication is authorized.

## Milestone 3 Phase 5D2a: Vertex offline qualification plan preparation

Extend the existing repository qualification workflow with a separate immutable
version-2 complete candidate and read-only exact-digest verifier. Preserve the
original deferred proposal and historical OpenAI/Anthropic/Developer harnesses and
evidence. Reuse clean-source admission, production preparation, strict output
contracts, physical identities, byte commitments and qualification-only context.

Support independent `api_key` and `adc` plans, each explicitly configured for a
project, `gemini-3.1-flash-lite`, `global`, API v1beta1 and SDK 2.34.0. Each has four
synthetic cases only: independent one-trait rubric and forced-choice pairwise,
text and `response_json_schema`, items 001/002 and trait 01. Source and complete
mode/project/global routing bind each physical identity and request. No authority
transfers between modes. `response_schema` and production native remain unqualified.

Retain full seals privately outside Git. Public reports contain hashes/redacted
routes. Verify actual installed SDK source and reconstruct complete SDK URL/body
bytes without clients/credentials/network; compare actual HTTP in synthetic
interception tests. Reject altered region, project, mode, model, schema, payload,
source, budget or physical IDs, injected authorization and changed artifacts.
Read-only verification must leave all evidence unchanged.

Review Vertex standard global pricing independently. Complete request bytes,
repeated schemas and conservative framing give 23,552 input plus 2,048 output
tokens at the default 512 output/case, $0.008960 estimated per mode. A $0.02
proposed estimated ceiling admits only fitting reservations; excess requires a
proposal revision. Planned requests 4, authorized 0, actual usage/cost unknown.
No discounts, zero-thinking inference or enforced billing-cap claim is allowed.

Account eligibility, API-key type/project association, billing, enabled API, IAM
and restrictions remain independently unverified. Express Mode keys require a
stop, with no fallback. Actual API keys, ADC credentials and `gcloud` are not
offline prerequisites; no keyring/credential access, discovery, OAuth, metadata,
executor, billable operation, promotion or publication belongs to this phase.
A future executor requires a separate reviewed merge and exact-source/plan consent.

Apply **Level 3**: exact-head protected-base **CI acceptance**, primary Linux/Python 3.11
suite/change-aware coverage, representative Windows/Python 3.12 and macOS/Python 3.11 and all seven
strict Linux R/jsonlite gates, including historical qualification/security
regressions. Local fast checks are development evidence; deferred hosted gates
cannot be called passed. After merge, construct fresh plans from clean merged
source following the [proposal guide](vertex-live-qualification-proposal.md).


## Milestone 3 Phase 5D2b: Vertex qualification executor

Implement the [dedicated executor](vertex-qualification-executor.md) by adapting
Gemini/Anthropic one-shot controls and reusing the shared engine, ownership,
preparation, receipt, diagnostic and recovery services. Keep source-bound plan2
and historical evidence immutable. Each api_key/adc plan separately binds the
fixed four-case global/v1beta1/SDK2.34.0/gemini-3.1-flash-lite scope, reviewed count
and cost reservation, independent digest, source, billable and capture consent.
Only the dedicated final HTTP guard can consume a candidate allocation. Production
native restrictions and the empty Vertex registry remain intact.

Use a fixed private sibling for the lock, separate authorization, durable SQLite
consumption and independent intent journal; verify all prepared bytes before any
credentials. Recover retained receipts without replacement requests. Uncertainty
stops the plan. Read-only reports verify strict assessments, exact model identity,
physical IDs, response/provenance hashes, orientation and nullable usage/charges.
Tests must intercept actual SDK HTTP using synthetic projects/credentials only,
block local ADC/keyring/metadata/network and exercise both modes, crashes,
concurrency, corruption, replay, cancellation, rejection and invalid output.

Acceptance is **Level 3**: record the automatic protected-base plan and require
exact-head CI acceptance, Linux/Python3.11 suite/change-aware coverage, full
representative Windows3.12/macOS3.11 and all seven strict Linux R/jsonlite gates,
including affected cross-provider security, historical evidence and recovery
regressions. Preserve failures and deferred checks accurately. No live operation,
credential retrieval, discovery, spending, merge, capability promotion or publication
is authorized. After independent review/merge, generate and independently verify
fresh plans from final merged source, review actual eligibility and reservations,
obtain separate consent for each mode, then conduct the minimal approved live
matrix and inspect evidence before any separately reviewed production promotion.


## Milestone 3 Phase 5D3: Vertex acceptance and production promotion

The [2026-11-11 acceptance record](vertex-live-qualification-acceptance.md) and
[complete independent audit](vertex-evidence-verification.json) retain the distinct
ADC source `59a45ec31e53de7ed9eb833f5876c0000d982bca` and API-key source
`db98be97654d8e918516618399d57ec8c28e4ec6`. Original clean checkouts and pinned
dependencies reproduce both canonical reports, each with four accepted requests,
valid assessments and exact model matches. The seven-line 403 correction changes
only confirmed rejection handling; success contracts agree. The unsuccessful
API-key history and all evidence bytes/membership/timestamps remain unchanged.

Two private reviewed profiles independently bind `vertex` /
`models.generate_content` / `gemini-3.1-flash-lite` / v1beta1 / google-genai2.34.0 /
global, authentication mode and private-project route hash. Only native
`vertex.generate_content.response_json_schema` one-trait `rubric_scores` and
`pairwise_forced_choice` are promoted. Eligible ordinary native/auto execution
uses that mechanism; other native fails, nonstrict unknown auto retains text,
and strict unknown fails. Grouping, explanations, ties, response_schema, other
models/routes and broader generation/batch capabilities remain unqualified.
No runtime registration API or qualification-to-production grant transfer exists.

Selection1 additively represents native/supported/reviewed decisions under the
existing manifest7/output7/request7/transport5 contracts. Exact qualified routes'
authority/context and frozen commitments change, including text and candidate
contexts; unmatched scopes preserve the historical empty-profile identity. Old
manifests/plans require their original clean source/dependencies and are never
migrated, reselected or exempted from integrity checks. Normalized JSONL/CSV/R1
and all historical provider identities remain unchanged.

Level3 exact-head protected-base CI acceptance requires primary Linux suite and
change-aware coverage, representative Windows3.12/macOS3.11 and seven strict Linux
R/jsonlite gates, with cross-provider security/history/recovery regressions.
Synthetic production fixtures cover each mode and exact routing without real
projects or credentials. Additional provider calls, qualification, credential or
keyring access, spending, publication and merging are outside this phase.

## Milestone 3 corrective work: Issue #56

Default new rubric/CJ runs to OFF, retire new-run auto, and seal independent cache
policy revision 2. Exact supported OpenAI routes commit/serialize explicit-only
mode without breakpoints; unsupported scopes fail preflight. Preserve historical
auto/off, request bytes, retries and CLI resume under omission-as-revision-1.
Explicit semantic breakpoints remain the separate dependent Issue #57.

Acceptance covers pinned SDK bytes on both endpoints, native/Flex/reasoning
coexistence, unsupported scopes before credentials, genuine pre-change runs,
strict configuration, immutable retry/recovery and reported cache usage consumed
in R. Keep all seven strict local R gates and the automatic risk-based local and
hosted requirements; no exploratory paid campaign or duplicate complete grid.
Leave the PR unmerged for independent review. No live calls, credential access,
qualification promotion, publication or cache-retention overrides are authorized.

## Milestone 3 corrective work: issue #38

Implement shared Markdown rubric/criterion/essay blocks, exact positional CJ wire
validation and original-ID normalization. Seal assessment presentation revision 2
on new requests, preserve omission-as-1 historical reconstruction and retries,
and keep source-bound qualification fixtures immutable. Do not implement issue
#39. Native selection must require evidence specific to the changed contract.

Acceptance follows Level 3: focused rendering/schema/protection/provider/recovery
regressions, genuine main-produced historical stores, primary Python 3.11 suite
and change-aware coverage, all seven strict Linux R gates and representative
hosted Windows/macOS. Applicable resource/package stages follow the automatic
risk plan. Extend the existing export-to-R gate with actual alias-derived
original-ID results. Exact offline prompts/schemas use synthetic essays and the
supplied Internet/travel writing task. Final-source verification and the unmerged
PR are reported separately from implementation and live qualification.

## Milestone 3 corrective work: Issue #39 PR1 and PR2

PR1 implements explicit Standard defaults, provider tier mappings, additive
service-policy versioning, account/tier native qualification boundaries, served
tier observations and bounded SDK/HTTP/overall deadlines. Preserve historical
commitments and all seven strict local R gates. No production qualifications or
study calls are added. Missing tier evidence preserves independently valid
assessment results while a durable review gate stops later submissions across
restarts; unexpected tier mismatches remain integrity failures.

PR2 is deferred: 30 main-study configurations from 50 distinct Standard/Flex
configurations, exact original study content, native previews, and separately
authorized bounded pilot/smoke execution. The main protocol is Flex-first for
OpenAI/Gemini and Standard for Anthropic, with all six Standard selections kept
separately selectable. Pilot coverage may remain incomplete at a cumulative
budget/deadline boundary; seal deterministic order and explicit per-scenario
output caps within token reservations. The 24-call comparison tests feasibility,
not scoring equivalence. Follow the [handoff contract](service-tiers.md).

Each PR must pass high-risk source-bound offline/local/hosted acceptance, receive
independent review, and remain unmerged. No credential access or live submission
is authorized without a subsequent explicit exact-source/plan/account/budget grant.

### Issue #39 revised PR2 sequence

PR2-A implements the [typed reasoning prerequisite](reasoning-controls.md),
including exact SDK/native/tier coexistence, conditional sampling validation,
immutable controls, historical reconstruction, no private reasoning retention
and strict Python-to-R provenance. PR2-B supplies the original 50 configurations,
30 main selections, guarded shared harness and original 42/24-call proposals.
PR2-C supplies separate 24-call reasoning and 8-call temperature proposals.
The main library continues omitting reasoning, temperature and top-p overrides.
All three changes require high-risk acceptance at their own exact source and
independent review; no implementation or passing fixture authorizes live calls.


### Issue #39 PR2-B offline implementation boundary

The [original study package](../examples/study-native/README.md) supplies the
50 distinct native configurations, 30 main selections, source verification,
complete 26-per-essay/13-per-pair plans and separate reversal audits. The shared
CLI-first harness owns source-bound candidate admission, exact request sealing,
independent consent, conservative per-served-outcome prices, durable suite/campaign
reservations, zero-retry execution/recovery, safe reporting and existing exports.

Both original proposals remain unexecuted. Missing account/native/tier/billable-token
or price evidence blocks sealing; passing offline SDK fixtures establishes no
production qualification. Optional controls stay omitted and their PR2-A
qualification boundary remains intact. PR2-C suite definitions are deferred.

Acceptance is high risk at the final committed source: automatic protected-base
selection, local Linux/Python 3.11 correctness and historical branch-aware coverage,
serial/durability/resources and applicable package checks, seven strict R gates
plus actual study-to-R fixtures, and hosted Linux/Windows/macOS functional checks.
Retain exact-source evidence outside the checkout and report passed, failed,
deferred and unexecuted checks in the draft PR. Leave it open and unmerged for
independent review; implementation and acceptance authorize no provider operation.

### Issue #39 PR2-C offline implementation boundary

The separate 24-candidate reasoning and eight-candidate temperature matrices
reuse the accepted PR2-B source verification, preparation, guarded execution,
durable reservations/recovery and evidence/export interfaces. The original
50/30 library and 66/$10 sub-cap remain unchanged. The proposed 98/$16 aggregate
requires separate future approval. Exact controls and paired 8,192/4,096 output
caps are source-bound; no unsupported scope is substituted or promoted.

High-risk final-head acceptance retains local branch-aware coverage/history,
all seven strict R gates, applicable resources/durability/package installations
and protected-base Linux/Windows/macOS functionality. Actual synthetic SDK-to-R
tests extend explicit/omitted control provenance and retain original CJ reversal,
attempts, mappings, missing values and once-per-physical-call usage assertions.
A distinct bounded test-efficiency audit compares accepted PR2-B, feature-complete
PR2-C and any subsequent optimization, preserving executed lines/arcs and all
behavioral assertions. It cannot lower coverage, thresholds or CI policy.

### Issue #39 operational launch boundary

Add selected GNOME Keyring process credentials, deferred study lookup after
admission, bounded one-request execution and a final-source operator procedure.
Keep all four suites, experimental/source commitments, original and extended
nontransferable allocations, immutable start times and no-replacement recovery.
Implementation remains offline and synthetic; account evidence, final merged
proposals, independent billable/capture consent and operator initiation remain
separate live gates. High-risk final-head acceptance retains local coverage/history,
all seven strict R gates plus a paused SDK-export R fixture, applicable durability,
resource/security/package checks and hosted Linux/Windows/macOS functionality.
