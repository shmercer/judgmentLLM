# Recorded design decisions

## Issue #113 public execution intent

A user expresses intent to execute a supported operation by invoking ordinary
scoring, start, submit or eligible resume with configured credentials. This
also applies to scripts and installed R clients. The independent-verifier
proposal is superseded for ordinary execution. Retain local preparation and
recovery identity, route capabilities, and original account binding where
required. Source-bound grants, consent and budget controls continue to govern
delegated qualification tools. The first implementation covers grouped
OpenAI Decisions rubric live and managed bulk-live. See the
[gate inventory and follow-up slices](public-execution.md).

The Gemini rubric result handoff extends the existing sealed-membership
and result-link checks with the route's native V4 physical provenance.
A separate receipt version identifies that provenance to consumers.
Direct Jev rubric runs reuse bound preparation and the settled-cut verifier
in live and managed bulk-live. The Jev receipt identifies physical provenance
V3. Bound recovery sends only eligible original work and leaves uncertain
sends unresolved. Explicit subset retries require account continuity evidence,
which this bound route cannot establish.
[Gemini rubric handoff](data-contracts.md#gemini-decisions-rubric-result-handoff-v3) ·
[Jev rubric handoff](data-contracts.md#typesafe-jev-rubric-result-handoff-v4)

Independent live Jev Choice with explicit pair presentations reuses the V10
System One seal and the V2 comparative handoff. The bound Jev comparative
seal selects a settled original cut with the existing V5 occurrence schedule
and V3 physical usage. The result verifier joins the original question,
occurrence, invocation and terminal canonical outcome.
[Jev comparative lifecycle](cli-spec.md#typesafe-jev-bound-comparative-start-and-recovery)

## Issue #61 PR C: independent production evidence and filtered replay

Use additive production complete-response evidence2/acknowledgment3 rather than
relaxing synthetic acknowledgment2. Physical provenance2 and bundle/report2 bind
the corresponding production limits and evidence. Independently bind original
response and retained representation in evidence3. Preserve parser-derived
findings and original attribution before filtering; verified full-capture replay
reuses the same interpretation and physical usage. Minimal uncommitted content
remains unresolved. See [the adapter contract](openai-decisions.md). This implements
offline support and grants no live qualification or publication authority.


PR #62's merge accepted D1–D4; independent review subsequently approved PR B.
[The B implementation record](decisions-lifecycle.md) adds the V4/synthetic shared
lifecycle, preserving the contracts below. Its reviewed schema-3 marker amendment
is limited to named response-backed refusals with all existing evidence guards.
D5 remains deferred to the separately reviewed Google migration before E.


## Issue #61 PR A: native Decisions architecture and release sequence

**2026-11-15 — approved issue scope; detailed architecture proposed for review.**
M4 now implements OpenAI Decisions, TypeSafe Jev and Gemini Decisions in that
order, with required shared-input multi-question rubric/CJ requests. This
supersedes the 2026-11-02 provider list's omission of Gemini Decisions and older
rubric-only grouping/M4 two-provider wording. Together/Ollama live completion
moves to lower priority without being removed. First alpha is deferred to an
explicit post-M5 go/no-go; the intended all-provider qualification criterion
remains for that review. Earlier milestone and qualification records stay intact.

The [architecture and concise decision ledger](native-decisions-design.md#9-decision-ledger-and-handoff-gate)
make D1–D4 explicit: a new immutable grouping/configuration boundary, atomic
member salvage, explicit CJ presentation membership and response-bound physical
acknowledgment with nullable real remote IDs. These are recommendations requiring
high-reasoning independent review before PR B, not silently accepted project-wide
choices. D5 recommends a reviewed Google SDK3.x migration only after existing
Developer/Vertex compatibility evidence, with review before PR E changes pins.

The [PR #62 architecture review](https://github.com/shmercer/judgmentllm/pull/62#issuecomment-6901792039)
recommends D1/D2, supports D3 conditional on presentation-level scheduling,
accepts D4's direction with authoritative/uncertain-response adapter tests and
prefers D5 without approving dependency changes. The D3 clarification specifies
one source-presentation schedule before criterion projection, a versioned input
example and SCHED1's seeded repetitions/reversals. The revised head still needs
independent acceptance and merge before PR B; this PR remains open and unmerged.

PR A adds no executable schema, adapter, migration, test fixture, dependency or
qualification. PRs B–F own implementation and exact-source acceptance. No
credentials, live requests, merge or alpha publication is authorized here.

## Issue #56: cache policy revision 2

New runs default to OFF for both assessment kinds; user-selectable auto is
retired. Seal cache revision 2 independently of RunSpec and provider protocols;
historical omission remains revision 1 for exact replay/retry. The two exact
OpenAI model scopes on each endpoint use explicit-only wire mode with zero
breakpoints. Unknown routes fail safely. Gemini's inability to disable implicit
caching is a nonblocking preflight warning. Reported OpenAI cache writes use
additive usage semantics 2, preserving missing values and all historical bytes.
See [cache policy and migration](prompt-caching.md).

## Issue #57 offline cache candidate

Seal explicit semantic markers as cache revision 3 for exact
Luna Responses Standard live with native output and SDK 3.42.1. The
documented 30-minute default minimum applies. Optional redacted prefix estimates
are independent of admission, wire and recovery. Provider submission stays
blocked pending separate qualification. [Cache policy and diagnostics](prompt-caching.md)

## PR #50 review: explicit sampling and reviewed bounds

Native qualification gates every explicit temperature/top-p override even when
reasoning is omitted. A reviewed sampling-only control scope records absent
reasoning, exact sampling, account/tier and demonstrated features; an empty scope
grants nothing. Default controls and output-cap-only history remain unchanged.
Documented reasoning augmentation fills unknown numeric facts by intersecting
reviewed bounds, preserving unsupported status and incompatible combinations.
Reasoning syntax never upgrades an existing reviewed restriction.

**Date:** 2026-11-02. **Status:** approved design direction; implementation and API qualifications pending.

| Area | Decision |
|---|---|
| Name | JudgmentLLM; repo `shmercer/judgmentllm`, planned PyPI `judgmentllm` |
| Purpose | General LLM judgment infrastructure, both pairwise and direct rubric scoring |
| Providers | Match `pairwiseLLM`: OpenAI Chat/Responses/Decisions, Anthropic, Gemini Developer, Vertex AI (Gemini focus), Together, local Ollama, TypeSafe AI Jev |
| Rubric | Arbitrary ordered categories, no continuous scales in initial release; enforce endpoint-specific limits |
| Scores | Retain all returned score data; expected value is primary if category probabilities exist; do not imply comparability with categorical model outputs |
| Explanations | Scores only or scores plus explanations; fail clearly when an endpoint cannot supply requested explanations |
| Traits | Arbitrary stored trait count; independent evaluation by default, grouped configurable; explicit, deterministic partitioning when necessary |
| Exemplars | Zero to many; IDs, text and optional trait/level scores, rationales, annotations; no automatic dropping/selection; warn/error on context overflow or unknown limit |
| Prompts | Fully editable text prompts with accessible placeholders; advanced Jinja2 opt-in; no arbitrary JSON API requests |
| Pairwise | Forced winner default, optional ties where compatible, repetitions and presentation-reversal audits, optional explanations when available |
| Cache | New runs default off for both tasks. Explicit semantic markers have an offline candidate. Historical auto/off retain sealed revision-1 semantics. [Cache policy](prompt-caching.md) |
| Execution | Live (provider tiers where supported), native Batch (where supported), and managed bulk-live; no unapproved fallback in model/tier |
| Generation | Optional strict RunSpec generation controls, separate from execution and pairing seed; preserve omission, validate exact model/endpoint capabilities, commit requested values for reproducibility |
| Scale | Design for 100,000 response input, hundreds of traits, thousands of stored exemplars; do not hold entire work in RAM |
| Data | CSV/JSONL, optional Parquet, Python and R data frames; stable long-form outputs and complete audit records by default with opt-out |
| Retries | Transient transport errors automatically with bounded backoff; malformed/completed judgments retained, re-score only on explicit request |
| Cost controls | Local validation always; optional plan/dry-run with estimated cost, request count and budget ceiling |
| Runs | Immutable manifest after submit; new run ID when spec changes; resume without blind duplicate submission |
| Models | Auto-generated reference catalog; distinguish discovered/implemented/qualified; omit primarily coding-only models from recommended catalog without blocking user-supplied IDs |
| Dev stack | Python>=3.11, pure Python, uv, Hatchling, Pydantic 2, PyYAML, Jinja2, Typer, asyncio, official SDKs, SQLite, pytest, Ruff, Pyright |
| Packaging | Standalone Python/CLI; optional provider dependencies plus `[all]`, PyPI and GitHub; functional CLI-first `rubricLLM` wrapper in Milestone 6 |
| R integration | Canonical JSONL/R-compatible CSV file contracts; CLI-first through `processx`; `reticulate` optional secondary; statistics remain in R |
| HTTP | FastAPI is a committed late-stage development milestone (Milestone 7) after core/CLI/providers/batch/R bridge. Installed only via optional `[api]` extra; local loopback-only and single-user without authentication. No remote or multi-user features in this scope. Early library/CLI prereleases may precede HTTP support. |
| Licensing | MIT; see the repository LICENSE |
| Qual tests | Manual option and before every release, separate from offline CI |
| Numeric labels | Ordered category indices equally spaced by default for nonnumeric labels; allow explicit numeric mapping; preserve original labels |

## Milestone 0 implementation decisions (2026-11-02)

- The initial package development version is `0.1.0a1`. The baseline implements import/version information and CLI help/version only; assessment schemas and operations remain assigned to later milestones. README, CLI, and data-contract status wording now distinguish the working foundation from the unimplemented assessment features.
- Use the existing uv 0.13.6 installation for local development. Keep dependencies in the repository's ignored `.venv`, commit `uv.lock`, and use locked syncs in CI and routine development for reproducible environments. Typer is the only direct core runtime dependency; provider, Parquet, and HTTP dependencies are optional extras.
- Update the Together dependency baseline from SDK v2 to `together>=3,<4`, as explicitly selected during Milestone 0 planning. The [official v3.0.0 release](https://github.com/togethercomputer/together-py/releases/tag/v3.0.0), published 2026-10-22, supersedes the version named in the original provider matrix. No adapter implementation or live qualification is implied.
- Use the official [`typesafe-sdk`](https://docs.typesafe.ai/sdk/python/) rather than a new HTTP adapter dependency. The official maintained Python client was confirmed during dependency inspection. Replace the original Jev reference URL, which identifies itself as unaffiliated with TypeSafe AI, with official SDK documentation.
- Record MIT as the existing repository license, correcting the earlier proposed-license wording without changing the license terms.

## Deliberately unresolved and nonblocking

- PyPI project name can only be claimed by a successful first release / publisher registration; availability not guaranteed by search.
- Provider capability details, quotas, token limits and permitted caching/priority controls must be checked against authoritative docs and live qualification before a feature is marked supported.
- The initial public Python function signatures and schema version 1 are finalized in Milestone 1; see `python-api.md` and `data-contracts.md`.
- Support for native Vertex Gemini batches is in scope, but Google Cloud project, location, GCS/BigQuery inputs and IAM dependencies require separate documentation and qualification.

## Milestone 1 implementation decisions (2026-11-02)

- Advance the development version to `0.1.0a2`; schema version remains integer `1`, including when omitted for convenient Python/YAML construction. Explicit unsupported versions are rejected; no migration is implied.
- Use strict Pydantic models with unknown fields forbidden and JSON-only metadata. Numeric scalar labels are retained in `source_label` and normalized to string category keys. Require complete explicit mappings; invalid wholly numeric defaults fail instead of the draft's ambiguous index fallback. Mixed scales use indices and warn when numeric labels differ from those codes.
- Provider-selected categories (`category_label`) and probability-derived modes (`modal_category_label`) remain separate, with separate numeric codes. Never infer selection. Use mapped expectations as primary when a complete valid distribution exists. Store the original probabilities, raw provider expected index, and effective configurable absolute sum tolerance (default `1e-8`). Equal probability maxima use the first category in rubric order.
- Preserve exact exemplar blocks and selected ID order in simple and advanced prompts. A small Jinja AST validator and post-render identity accounting enforce inclusion without a custom interpreter or text-substring matching. Advanced layout supports nonnested loops over documented lists; protected assessment blocks remain verbatim. Rendering limits fail rather than truncate and do not limit stored assessment size.
- Pair inputs use response ID references, with separate `PairwiseCriterion` instructions. Inline pair text and abstention are deferred; explicit ties are supported by compatible custom templates. Pairwise exemplars cannot carry ordinal scores without a rubric.
- Pair scheduling is a lightweight pure iterator. Input/repetition order remains stable; a portable versioned SHA-256 rule chooses presentation independently for each source occurrence/repetition. Reversals use the exact opposite. Every scheduled judgment has a unique occurrence ID, separate from original pair identity. The helper rejects already-expanded inputs rather than overwrite their scheduling provenance.
- Structural plans are lazy, independent by default, and accept explicit fixed groups or deterministic auto splitting against known positive trait-count limits. Do not infer context capacity or provider capability. No token/cost estimation, provider-specific scheduling, persistent execution, or submission is implemented.
- Keep execution mode/cache/tier/concurrency as typed intent declarations. Retry, batch-operation, and budget fields remain deferred and are rejected as unknown rather than accepted in arbitrary dictionaries. Capture intent does not create audit stores in this milestone.
- Normalized JSONL retains all fields; CSV uses JSON cells for nested values, `\N` for null, and escapes literal leading backslashes. Streaming readers store seen IDs and current records, not the response-by-trait product. Pair preview retains only the two selected texts.
- Implement only `templates list/init/preview` CLI additions. Reserve the full execution CLI for Milestone 2 and future synchronous `run_live` / asynchronous `arun_live` services.

## Milestone 1 pre-merge hardening and R interoperability (2026-11-02)

- Keep schema version 1 and unreleased package version `0.1.0a2`; canonical normalized JSONL/lossless CSV columns are unchanged. Writers, rather than all Python model assignments, form the export-validation boundary. Reconstruct complete current data per record, including copied unknown fields, with field-name validation for aliased generic models. Reject invalid data and validator-induced repair. Direct Pydantic serialization stays a low-level operation.
- Add streaming `export_pairwise_r_csv` and `export_rubric_r_csv` as derived all-attempts audit views. Keep all supplied records. Use a configurable `NA` missing marker, rejecting collisions rather than losing literal strings. Preserve leading zeros through explicit character import in R. Original and presented probability orientations are separate; outcomes always come from observed judgments.
- Require explicit `(run_id, task_id, attempt_id)` selection for analysis examples. The binary `pairwiseLLM::build_bt_data()` adapter drops ties/missing winners, whereas direct tie-capable models have a separate contract. Its BTL results builder replaces occurrence IDs and fabricates timestamps; retain original audit data and a row crosswalk. See commit-pinned source references in `r-interoperability.md`.
- Prefer `first_response` and `second_response` in built-in templates; retain legacy presentation-order aliases unchanged. Do not reinterpret left/right render arguments or original item IDs.
- Enforce the independently documented OpenAI Decisions 2–10 level boundary in preflight; do not infer identical constraints for other endpoints. TypeSafe documents a maximum of ten criteria and recommends at least two, without independently establishing the same enforced minimum. Its verified maximum may be supplied by `CapabilityProfile`; no new Jev adapter/rule is implemented.
- Treat R interoperability as a continuing design requirement, while the fuller bridge/wrapper remains Milestone 6. Milestone 2 must capture immutable input/prompt/provider-payload hashes before submission, detect changed references on resume, and never blindly reuse submission identity for changed content. Original task/pair/request/attempt IDs remain preserved. No execution/persistence work is included in this pass.

## Approved R architecture and standing acceptance (2026-11-02)

1. JudgmentLLM remains a standalone Python library and CLI. R clients use the same validated services and result contracts.
2. Canonical JSONL and documented R-compatible CSV are the cross-language exchange formats. Preserve canonical audit records; derived R tables retain explicit outcome/score semantics and provenance.
3. The ordinary R workflow is CLI-first, normally using `processx` to invoke the installed executable and read files/structured output.
4. Milestone 6 must deliver a functional thin R wrapper, provisionally named `rubricLLM`, for configure, validate, plan, submit, status, resume, and collect operations. Documentation alone does not satisfy that deliverable. The wrapper does not duplicate Python execution, provider adapters, persistence, or scheduling.
5. For this integration, `pairwiseLLM` consumes JudgmentLLM files for statistical analysis rather than embedding Python or becoming another execution engine.
6. `reticulate` is an optional secondary route for users choosing to embed Python. It is not the primary R architecture or a compulsory dependency of the core or ordinary R workflow.
7. FastAPI remains a committed Milestone 7 deliverable, installed as an optional extra. An HTTP server is not required for ordinary R or `rubricLLM` use.
8. R-to-Python calls operate on whole runs/files or appropriately sized task groups/batches, not one Python process per judgment. The Python service owns request execution and durable identities.
9. Statistical fitting, comparative-judgment analysis, and calibration remain in R; no statistical engine is added to the Python core.

R interoperability is an acceptance condition throughout subsequent milestones, not work deferred entirely to Milestone 6. Strict R round-trip tests generate synthetic Python exports and import them in R with `JUDGMENTLLM_R_STRICT=1` and required `jsonlite` distribution/mapping checks. Missing prerequisites fail that check; optional pairwiseLLM checks may report separately. Retain the existing Python matrix and 90% coverage gate. Current export, tie, attempt-selection, orientation, and provenance contracts remain unchanged. The functional wrapper, execution CLI, and HTTP service are future deliverables, not implemented by this documentation correction.

## Milestone 2 generation configuration foundation (2026-11-02)

- Begin Subphase 2 with optional `RunSpec.generation`, accepting strictly typed `temperature`, `top_p`, and `max_output_tokens`. Omission, null, and an empty generation object all mean no requested controls. Sparse serialization retains explicit zero values and never supplies provider defaults.
- Keep generation separate from execution controls and top-level pairing/presentation `seed`. Reserve `top_k`, ordered `stop_sequences`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, a separate `generation.seed`, and typed reasoning/thinking controls for additions owned and validated by the implementing adapters. Unsupported extension keys remain errors; arbitrary provider JSON is not accepted.
- Scope generation capability evidence to provider, endpoint and model. Known unsupported values/combinations fail preflight; unknowns remain explicit and obey `strict_capabilities`. No built-in cloud capability matrix, model allowlist, provider request builder or live qualification is introduced by this foundation.
- Commit requested generation identity separately from capability evidence. Include it in the eventual full manifest and prepared-payload commitments; changing a requested value is incompatible with resume under the same frozen specification. Preserve global canonical hashing behavior and existing Milestone 1 request IDs for no-generation configurations; explicit controls enter request context identity while item/pair/task IDs stay stable.
- Retained generation-only fixtures exercise immutability and compatibility foundations; they are not complete executable run manifests. Source freezing/indexing, complete manifest publication and operational resume remain subsequent Subphase 2/lifecycle work.
- Milestone 3 implements and tests provider/model/endpoint parameter mappings; Milestone 4 rejects generative settings inapplicable to native score/decision endpoints; Milestone 5 proves live/batch parameter parity; Milestone 6 passes the same configuration through `rubricLLM`. Required offline R provenance checks continue from the current foundation.


## Milestone 2 Subphase 5 public lifecycle decisions (2026-11-04)

- Retain package `0.1.0a2`, all existing schema versions and normalized/R columns.
  Expose lifecycle services through thin public wrappers; structural `validate_run`
  and `plan_run` keep their existing meanings. Complete validation and exact input
  counts use the immutable preparation pipeline.
- Execute only exact `mock` / `synthetic` configurations. Other provider names
  remain valid for existing offline use but cannot silently execute through a
  substitute adapter. Native batches, managed bulk-live, cloud adapters and
  actual caching controls remain deferred.
- Put explicit subset retry controls on `resume`: repeated `--retry-task`, required
  `--retry-id`, and explicit `--allow-completed`. One operation selects from one
  original request and retains the existing prior-outcome and attempt-limit rules.
- Keep mock fixtures outside RunSpec and runtime persistence. Default service
  ledger is `<store>/mock-service.sqlite3`; custom fixture/ledger inputs must be
  supplied again. Missing or changed evidence cannot authorize resubmission.
- `run` and `resume` block in their CLI process. JSON mode separates one stdout
  control envelope from stderr diagnostics and process exit status. Hard death
  cannot promise a final envelope or provider cancellation.
- Add installed-CLI lifecycle acceptance as the seventh strict R/jsonlite gate;
  retain all six existing gates. Base R uses separate stdout/stderr files and
  independent CLI processes. Heavy fault matrices and scale qualification stay
  outside this small R fixture.
- Require six local OS/Python 3.11/3.12 lanes on the final commit. Hosted CI retains
  Ubuntu/macOS 3.11/3.15 plus Windows 3.12 and optional full Windows 3.11 dispatch.
  Local results do not establish hosted 3.15 qualification.

## Milestone 2 Subphase 6 candidate (2026-11-05)

- Prepare development version `0.1.0a3` before freezing final qualification.
  This identifies the candidate, rather than declaring acceptance or publishing
  a release. Exact-commit local evidence remains outside the tracked source tree.
- Permit only the explicitly qualified a2 producer under the a3 consumer, in
  addition to each supported version reading itself. Preserve original manifests,
  payload/attempt/submission identities, schema versions and historical exports.
  Unknown producer/consumer transitions remain rejected; no migration framework
  or schema migration is introduced.
- Retain a small genuine baseline-a2 synthetic fixture in routine CI and require
  the broader installed a2-to-a3 boundary matrix separately. Never manufacture
  old state by substituting a version field in an a3-produced manifest.
- Keep complete 5,000-by-20 qualification separate from routine CI unless actual
  hosted complete-job measurements establish adequate margin. Preserve all
  existing resource parameters, limits, R gates and job deadlines.


## Milestone 3 consolidated design proposal (2026-11-05; not implemented)

The [authoritative design](assessment-output-design.md) and its supporting
[prompt examples](assessment-prompt-examples.md) /
[provider evidence register](assessment-provider-evidence.md) consolidate the
requested direction into reviewable proposed contracts. This entry does not
claim these interfaces have shipped or authorize implementation in this PR.

- Three model-facing rubric layouts: `together` by default, `scores_first`,
  `explanations_first`; one call per configured trait group. Nondefault order
  requires explanations. Match separated arrays by trait ID; preserve sibling
  salvage with complete score/explanation validation per successful member.
- Retain sandbox/protected-block safeguards and `output_instructions`; v2
  built-ins omit empty exemplar sections, while every supplied exemplar remains
  exact and ordered. Output schema/local validation stay independent of prose.
- Prefer compatible native schemas through typed `structured_output=auto`;
  `native` requires a tested translation and `text` explicitly uses inline schema.
  Fallback is decided before request commitment, with diagnostics. Native
  projection limitations remain explicit and local validation mandatory.
- Requested/observed visible order is separate from documented provider order
  and inaccessible internal reasoning. Preserve ordered serialization separately
  from canonical hashes; mismatches diagnose rather than automatically rescore.
- New generative forced-choice wire needs only `winner_id`; accept historical
  explicit false, normalize tie=false, retain explicit tie policy and every
  original/presented/probability/R outcome contract. Native scoring stays M4.
- Usage belongs to one physical submission/observation, retained in full/minimal
  capture including failures, unknown values null and provider semantics intact.
  Preserve legacy normalized token columns for historical reading; new adapters
  leave them null and export joinable usage separately.
- Reasoning effort/request is separate from retention and assessment
  explanations. Non-none reasoning capture explicitly authorizes that documented
  type under full capture. Unsolicited sensitive blocks are removed from retained
  evidence, with derivatives labeled; no complete internal-trace claims.
- Shared SDK-backed resolver serves adapters/status/verify/smoke. No secrets or
  private identities in configuration/evidence/diagnostics; status is offline.
  Use documented key precedence, conservative unknown ADC, initial API-key-only
  Anthropic/Together resolution without implicit alternative-source fallthrough.
- `auth status` Python/CLI is mandatory M3, with typed JSON under the existing v1
  control envelope; optional missing sources succeed, unmet `--require` exits 2.
  `auth verify` implements suitable protected non-generative checks provider by
  provider, never hidden generation. Auth acceptance is not live qualification.
- Live synthetic smoke requires explicit model, billing authorization where
  applicable, bounded calls/output and feature-specific qualification records.
  Ordinary CI remains credential-free and offline, including real Python/CLI/R
  synthetic joins and all existing strict R/jsonlite gates.
- Explicit future RunSpec v2 gates new configuration/renderer behavior. Preserve
  v1 artifacts/identities and normalized result schema 1. Version linked evidence
  and any internal persistence extension deliberately, with no automatic old-store
  migration. This design PR changes no package or schema versions in code.

Review-sensitive choices and pending provider qualifications are collected in
section 13 of the design. M3 lands in small coherent PRs; M4 native endpoints
reuse auth/evidence, M5 adds durable bulk/batch parity, M6 exposes implemented
features through the thin CLI-first R wrapper. No second R engine or HTTP
requirement is introduced.


## Milestone 3 Phase 3 offline credential boundary (2026-11-06)

- One immutable seven-provider authentication registry and one source-selection
  routine serve public diagnostics and future private SDK construction. No
  SDK, credential-file, metadata, network or `.env` discovery occurs here.
- API-key presence is distinct from verification. Blank sources are missing;
  selected whitespace/control-bearing values fail without normalization or
  fallback. Missing/rejected sources are null. Empty explicit filters inspect
  nothing; omitted filters inspect all registrations in stable order.
- Strict frozen status records enforce cross-field consistency. Validation and
  resolver errors are content-free, including structured Pydantic errors.
  Private key handles are nonserializable and have safe representations. Python
  private interfaces constrain intended usage; they are not a security boundary
  against arbitrary code already running in the same process.
- Vertex ADC stays unknown; local Ollama stays not_required without connectivity
  claims. Provider/model availability and qualification remain independent.
- Reuse CLI envelope version 1 and extend the existing installed-CLI R gate.
  Require the established seven local lanes, 49 strict R executions and five
  hosted configurations on the final head. Auth verification remains deferred.


## Phase 4C2: additive native V2 contracts

Keep all OpenAI Phase 4C1 V1 APIs, records, bytes and identities unchanged. Add
separate provider-neutral V2 projection and selection entry points rather than
expanding OpenAI-specific literal types or regenerating golden fixtures. Reuse
canonical schema generation/validation and detached source semantics. The evidence
envelope remains version 1; projection and decision versions become 2 independently.
No V1-to-V2 conversion or unified dispatcher is introduced.

Use explicit reviewed provider/endpoint/mechanism registrations and separate
Google schema-route identities. Keep exact native, SDK configuration and converted
format bytes distinct. Representation or SDK retention cannot establish endpoint
support or independently verified enforcement. Private synthetic profiles may
exercise positive decisions, while real-model acceptance remains unknown.
Prompt-schema repetition is route-specific documented guidance for 4C3, including
Together; it does not change rendering in 4C2. Durable native activation remains
a separate phase, preserving historical text-only execution.


## Phase 4C3: additive durable native transport

Use explicit RunSpec/PromptSpec 3 for typed mechanism intent, manifest 3 for a
recognizable durable boundary, renderer/output/prepared-request 3 for new content,
and separate transport-plan/commitment/physical-identity 1. Reuse unchanged OpenAI
V1 and provider-neutral V2 projections/decisions through explicit dispatch.
Preserve all old serializations and never upgrade historical text selections.

Freeze selection per physical request before rendering. Commit an acyclic plan
inside the full synthetic payload and then commit final payload bytes in a safe
receipt, anchored by immutable attempt rows and the manifest's streaming initial
index. Reuse existing append-only persistence and bounded indexed iteration;
introduce no database migration or second persistence engine.

Replay verifies original choices and exact representations without auto resolution.
Retries inherit family/route and publish independent subset commitments; failures
never select fallback transport. Full/minimal capture and source reconstruction
remain explicit. Private synthetic profile authority is mandatory for the new
execution seam; translators/evidence alone cannot activate a real adapter. Phase
5 owns full provider wire builders and authentication. Implementation acceptance
remains pending the exact-head qualification record.


## Milestone 3 Phase 5A: production OpenAI boundary

New OpenAI executions require explicit RunSpecV3, including text mode. The run
configuration version never identifies a physical protocol. A trusted synthetic
context selects historical manifest 3; an explicit production context selects
manifest 4 with `transport_protocol: openai-production-v1`. Reopening dispatches
from the sealed manifest before validating context and source reconstruction.
Neither protocol can migrate implicitly into the other.

Production output commitment 4, prepared request 4 and transport commitment 2
are additive. RenderedProductionPromptV1 reuses renderer 3's protected behavior;
RenderedPromptV3 remains attached exclusively to OutputCommitmentV3. OpenAI
projection 1, canonical contract 2, physical identity 1, registry schema 2 and
normalized exports remain unchanged. The transport plan remains outside the API
body; complete endpoint-owned JSON bytes are committed and checked before HTTP
forwarding. No credentials enter commitments.

Native production authority comes only from private reviewed exact-scope registry
records. The initial registry has no qualified models. Qualification contexts
permit offline compilation, not execution. Only the dedicated qualification
executor can consume an exact-plan/source/request-bound grant and shared budget.
Candidate reports cannot promote themselves. Ordinary production run/resume
cannot use qualification seals, contexts, or grants.

The SDK has zero retries and bounded nonstreaming HTTP. HTTP rejection and
uncertain acceptance remain separate. With store=false, a missing local response
cannot be reconstructed by a new call or presumed remotely retrievable. Production
reasoning-text retention is unavailable; reported reasoning counts remain usage.
Implementation, offline qualification and independently authorized live acceptance
are separate statuses; this change does not by itself establish live support.


## Phase 5A correction: independent assessment diagnostics

Separate extraction of a documented assessment-text component from whole-envelope
privacy retention and canonical scoring. Retain exact recognized text under full
capture, including malformed/invalid output, in a separately bounded protected
artifact; minimal capture remains hash-only. Keep fixed content-free diagnostic
codes and an additive version-1 receipt field, omitted when absent so historical
bytes and normalized exports stay unchanged. Read-only metadata inspection never
contacts a provider; explicit text inspection returns untrusted bytes without
printing them. No JSON repair, reasoning capture, rescoring or inferred historical
text is introduced.

New qualification plans use version 2 and fresh source-bound physical identities.
A positively terminal assessment failure can advance only to the next committed
matrix case; ambiguous acceptance or incomplete durability stops. Old plans and
first-live evidence remain immutable and reportable. Neither diagnostics nor
harness reports promote qualification into the reviewed registry. This correction
requires new exact-head offline/hosted qualification and separate live approval.


## Phase 5B: additive Anthropic Messages production scope (2026-11-09)

Keep the pinned Anthropic2.3.0 SDK and API2026-10-21. Actual installed source
confirms native `output_config.format`, Bearer API-key authentication, required
max_tokens and removal of sampling controls. Source hashes accompany deterministic
SDK fixtures; support in that SDK is not a serving-model qualification.

Use separate Anthropic authority and versioned manifest5/output5/request5/receipt3
contracts instead of broadening OpenAI V4. Reuse durable execution and evidence;
keep HTTP bytes, privacy and Messages interpretation provider-specific. Omitted
output limits seal an explicit4096 policy. No request-controlled thinking, tools,
headers, URLs or generic JSON are added. No Messages retrieval is invented.

Prepare four source-bound cases only. Reserve body-derived8192 estimated input
tokens and512 requested output tokens each when the audit supports that allowance.
At reviewed $3/$15 rates, $0.129024 reservation and proposed $0.15 estimated ceiling
remain estimates, not a guaranteed bill. Separate plan/source-bound billable
consent is mandatory; no Anthropic API operation occurs during this work.


## Phase 5C: Gemini Developer production scope (2026-11-10)

Keep reviewed google-genai2.34.0, v1beta, and both frozen Google projections.
Developer API only; explicitly disable enterprise/Vertex, ADC fallback, automatic
continuation/function calling, SDK retries, redirects, ambient URLs/proxies and
SDK replay recording. Preserve typed SDK transformations in physical body bytes,
including float controls, Schema casing and JSON whitespace/Unicode escaping.
The final HTTP guard rejects mismatches and repeated forwarding within an attempt.

Use separate Gemini manifest6/output6/request6/receipt4/diagnostic3 contracts and
exact mechanism-scoped qualification profiles. Reuse provider-neutral durable
execution and evidence; leave normalized results and R export schemas unchanged.
Reported thinking usage is separate from candidate output and never authorizes
thinking-text retention. Missing counters remain unknown, with no inferred totals
or precise cost. Uncertain non-retrievable outcomes never authorize resubmission.

Prepare only four synthetic proposal cases. The candidate gemini-3.1-flash-lite
has reviewed standard rates $0.25/$1.50 per million input/output, including
thinking. At8192 estimated input and512 requested output per case, reserve
$0.011264 within a proposed$0.02 estimate. This is not a provider-enforced input
or monetary cap. The plan/report-only harness has no executor or grant: a later
reviewed executor and exact-digest/source-bound human consent are required. No
live request or qualification promotion is authorized by offline evidence.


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
production native registry were preserved. The later
[2026-11-10 acceptance](gemini-live-qualification-acceptance.md) adds one reviewed
profile for two exact native features. Original source/authority commitments remain
immutable; affected historical reconstruction uses its original checkout.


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
scope, physical requests, rates, consent or executor. Verify with Standard CI, affected native and strict R tests, and the security,
credential, recovery and cross-provider regressions. No live requests,
credential/keyring access, capability promotion or publication is authorized.

## Phase 5D2a: complete offline Vertex candidates

Preserve deferred proposal1 and add plan2 with exact source, SDK, full request
and standard global project route commitments. Both API-key and ADC modes use
the same four synthetic cases but separate route-bound physical identities,
immutable seals, reservations and eventual consent. The current model card's
global/us/eu availability does not establish us-central1 or account eligibility.
An existing keyring entry does not establish a standard project authorization
key; Express keys are incompatible. ADC setup is operator-managed and now reported
complete, while billing, inference IAM and model eligibility remain unverified.

Reconstruct via existing production builders and installed SDK pure converters,
without constructing a client or reading credentials. Independently compare real
SDK HTTP through synthetic interception. Preserve the empty production registry,
all historical harnesses/evidence and canonical result/R contracts. No executor
or billable authority is added. Each plan reserves body-derived estimated input
plus output including thinking, admits only a fitting proposed $0.02 ceiling and
authorizes zero requests. Offline acceptance uses Standard verification and affected contract checks.


## Phase 5D2b: source-bound Vertex one-shot execution

Adapt the proven Gemini/Anthropic harness controls without changing historical
plan versions, production authority digests, normalized exports or other providers.
Use the existing engine and permanent cross-platform OS locks. Exact source,
independent plan digest, project/global/mode and explicit reviewed count, reservation,
$0.02 ceiling, billable consent and full synthetic capture consent are mandatory.
The ceiling is an estimate, not a provider-enforced cap.

The complete plan2 artifact inventory forbids adding execution files to its
sealed directory. Use one fixed private sibling, with immutable authorization,
atomic SQLite consumption and independent exclusive intents before forwarding.
A consumed request never receives replacement authority. Only positively terminal,
exact-model, supported canonically invalid assessments can advance under the
established matrix rule. Uncertainty, rejection, refusal, truncation, unsupported
output and reported-model mismatch stop. Strict read-only reporting rechecks
retained JSON/results and exposes safe provenance/response hashes. Mode-specific
credential selection stays inside the existing adapter; keyring access and
production native promotion remain excluded. See the [executor guide](vertex-qualification-executor.md).


## Phase 5D3: independent route-scoped Vertex production authority

Adopt the reviewed Gemini registry pattern with independent Vertex digest domains,
records and provenance. Match mode/project/location route hashes as well as exact
provider/endpoint/model/API/SDK/mechanism: an ADC success cannot authorize API-key
execution, another project or a region. Keep each evidence-producing source
commit in its own record; the later accepting commit is separate. The seven-line
403 correction changes confirmed rejection handling without changing successful
assessment contracts. See the [source analysis and accepted digests](vertex-live-qualification-acceptance.md).

Freeze native/auto decisions through existing production contracts and recheck
native authority before client construction. Keep original empty-profile hashes
for unmatched scopes. A matching promotion deliberately invalidates older frozen
contexts, including text and qualification candidates; recover historical stores
with their original clean source/dependencies. No migration, integrity exception,
runtime registration, harness-grant reuse or public schema change is introduced.

## Issue #38: independently committed assessment presentation

Use additive `presentation_version` 2 for all newly prepared requests and
previews, including existing RunSpec versions. Persisted omission selects 1;
serialization omits historical defaults. This revision versions both exact text
and CJ winner encoding without renumbering unrelated provider protocols or
migrating historical stores. Parent rubric ordering determines trait numbers;
descriptors never acquire inferred AND/OR semantics. CJ aliases are fixed by the
occurrence's presentation order, not another randomization seed. Validate wire
aliases before resolving to original IDs, even when source IDs spell an alias.

Share Markdown blocks across offline and production renderers; preserve legacy
branches, templates and source-bound native fixtures. Require a distinct
`assessment_presentation_v2` native qualification feature; old evidence never
qualifies the changed prompt/wire contract. New production text fallback and
strict/native rejection remain explicit until separately qualified. See the
[revision guide](renderer-revision-2.md). No issue #39 study package, provider
call, qualification promotion or publication is included.

## CI verification and resource isolation

Use [Standard verification](ci-optimization.md) for PRs. Extended CI runs the
native Python matrix, strict R and isolated resources. Keep resource
workloads, memory ceilings and deadlines unchanged.

## Issue #39 PR1: service policy and deferred study protocol

- General processing defaults to explicit Standard for new requests. The historical
  Issue #39 protocol used Flex-first OpenAI/Gemini selections and separate
  Standard configurations. Current study acceptance follows
  [Gate B](study-qualification.md#qualification-and-installed-r-acceptance).
- Commit service policy 2 additively; absent records retain legacy policy 1.
  Inherited requests retain original policy, payload, account scope and deadlines.
- Native authority includes account/project scope and service class. Old Standard
  profiles grant no Flex or new-account authority; no service scopes are promoted.
- Normalize provider-specific equivalences and expected downgrades independently
  of assessment validity. Unknown evidence is not an integrity assertion: preserve
  current valid scores, then enforce a receipt-backed stop on later nonstandard
  submissions, including after restart. Unexpected mismatches remain strict failures.
- Gemini's server timeout is an advisory hint. Enforce pinned SDK milliseconds,
  actual HTTP timeouts and a longer local overall deadline independently.
- PR2 owns 30 main selections / 50 distinct Standard/Flex configurations and a
  pilot that can stop with explicitly incomplete budget-limited coverage. Each
  scenario has a committed output cap within its reservation. No study executor
  or budget ledger is implemented in PR1. Both PRs remain unmerged for independent
  review; live operations require later explicit bounded authorization.

See the [service-tier contract and historical PR2 handoff](service-tiers.md).

## Issue #39 PR2-A: typed reasoning prerequisite

- Add frozen optional `generation.reasoning` for V3, with effort and mode kept
  separate. Omission is never expanded into a guessed provider default.
- Preserve existing numeric settings, historical serialization, original IDs
  and normalized exports. Bind new intent through generation, output and exact
  physical-payload commitments; changed controls cannot resume old attempts.
- Version reasoning interpretation independently from PR1 service policy.
  Exact documented/SDK facts do not promote native/account/tier/control support.
- Preserve pinned google-genai 2.34.0's actual nested `thinking_level` spelling
  and record its canonical `thinkingLevel` counterpart. Do not rewrite SDK HTTP
  bodies, bypass the final guard or accept arbitrary provider JSON.
- Keep the four future live suites independent, immutable and unexecuted.
  PR2-B/C retain the approved original content and 30/50 main library. See
  [reasoning controls](reasoning-controls.md).


## Issue #39 PR2-B original study and shared guarded campaign

Preserve the two original package inventories and all 312 previews. Reuse the
existing production renderers, pinned SDK adapters, preparation, durable run
repositories, evidence/redaction and normalized exports. A dedicated private
study context admits reviewed original output-cap facts for candidate compilation;
only the exact private study guard can forward an independently authorized case.
Ordinary production and all historical harness authorities keep their boundaries.

One typed cross-provider case/proposal/authorization path shares a conservative
budget journal. Reuse immutable publication, directory fsync and permanent OS
locks; keep physical attempt state in the existing repository. Suite starts and
forwarding intents persist before handoff, and uncertain reservations survive
process death. A user-level campaign binding prevents fresh state from resetting
the same source's allocation. A durable unknown-tier hold crosses both suites,
while independently valid assessments remain exportable. Pricing covers each
possible served outcome and reserves the worst case, without inferred rates.

Original configurations omit optional effort/mode/temperature/top-p and retain
50 configurations, 30 main selections and approved scenario caps. The 42/24-call
proposals retain separate $5 ceilings and the combined $10/66-call/11-active-hour
sub-cap. PR2-C contributes later definitions to this shared mechanism; it is not
implemented here. No production qualification, credential access or live call is
authorized by these changes. Exact-source acceptance and independent review are
reported separately from implementation.

## Issue #39 PR2-C independent control suites

Reuse the PR2-B proposal, source, execution, checkpoint and evidence paths. Add
only the approved exact effort contrasts and OpenAI effort-none temperature
conditions; preserve the original library and all production native boundaries.
An omitted control never receives its documented default as a requested value.
Extension configuration IDs and proof selections bind the condition and output
cap. Original cumulative consent remains independently protected; new suites
require explicit extended cumulative consent without replacing the old header.
All proposals remain unexecuted, blocked on account/pricing evidence and without
production promotion. See the [study guide](../examples/study-native/README.md).

## Issue #39 operational launch

Reuse GNOME Secret Service through a small Linux launcher without changing the
shared credential resolver. Metadata-only item search rejects ambiguity and
locked/missing entries before exact `secret-tool lookup`; selected environment
variables remain memory-only. The study launcher defers resolution to each
authorized case, inside the permanent campaign lock and after durable admission.
Vertex API-key mode remains explicit and separate from ADC and Gemini.
The launcher is checkout-only, with no public console entry point. Wheel and
sdist exclude it alongside the study module; installed public CLI smokes must
work without importing either helper.

Bounded `execute --max-new-cases` uses the existing final HTTP reservation boundary.
Return normally after durable evidence handling; add no pause journal schema or
authorization. Derive incomplete/held/complete suite state from retained evidence
and events, and return a transient invocation limit summary. Preserve all clocks,
caps, request bytes and recovery semantics. `check-admission` validates private
proofs and consent without keys or starting execution. Final live proposals must
be regenerated at the independently accepted merged commit. No implementation
test, lookup or readiness check authorizes generation.

## M5 PR2: native-batch ownership and evidence

Adopt the [provider-neutral native-batch contract](native-batch.md). Scientific
attempts and submission/control operations have separate identities. Durable
intent precedes a forward; authorized durable receipt precedes accounting.
Ambiguity is unresolved, not permission to resend. Successors require a later
explicit invocation, exact authoritative nonacceptance and a fenced old sender,
with a durable maximum of three instances including the initial operation.
Local stop and remote cancel-all are independent durable facts. Late job discovery
may admit only eligible cancellation for its exact accepted ID. Screen returned
bytes/keys/cursors before durable hashes. One audit cut preserves old exports
and all proven outcomes while reporting current conflicts separately.


## M5 PR3: OpenAI generative Batch

Adopt the OpenAI-specific transport, immutable file/byte/EOF binding and durable ready-first collection contract in [native-batch.md](native-batch.md#openai-generative-batch-m5-pr3). Keep Responses and Chat separate, schema 4 unchanged, manifest 13/audit 2 additive, cache OFF and native Batch authority empty. Unknown acceptance never permits resubmission. Independent review, exact-source offline/hosted qualification, key-safe runner attestation and explicit live authorization are separate gates.

## M5 PR4: Anthropic Messages Batch

Use a direct, journaled create and a single pinned result source. Gate public
remote controls before the writer, and use the locked SDK with an offline
transport for synthetic qualification. Require durable private HTTP
diagnostics for every Batch provider and implement Anthropic's typed records
in PR4. Merge the OpenAI diagnostics PR first, then rebase Anthropic PR4
onto the resulting main before exact-source qualification. Serving and paid
smoke authority remain separate. [Anthropic route and limits](native-batch.md#anthropic-messages-batch-m5-pr4).
