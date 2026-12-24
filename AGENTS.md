# Instructions for Codex and Contributors

## Read first

Read `docs/design-spec.md`, `docs/decisions.md`, `docs/data-contracts.md`, and the corresponding milestone in `docs/implementation-plan.md` before making a change. For changes to schemas, results, exports, execution services, or CLI interfaces, also read `docs/r-interoperability.md` and the cross-language acceptance gate in the implementation plan. For Milestone 7, also read `docs/http-api-spec.md`.

Before changing tests, fixtures/helpers, pytest configuration or CI metadata, read
the authoritative [verification policy](docs/ci-optimization.md) and
[testing guide](docs/testing-guide.md).

Use the [JudgmentLLM validation skill](.agents/skills/judgmentllm-validate/SKILL.md)
for focused validation, coverage diagnosis, or CI triage. For native Batch
contract work, also use the [Batch contract skill](.agents/skills/judgmentllm-batch-contract/SKILL.md).
Make the smallest complete change that satisfies the request. Check affected
callers and normal entry points, and reuse existing helpers and fixtures when
they preserve the contract. Verify the normal entry point for the change.

## Implementation principles

1. Prefer simple, readable Python and small cohesive modules over complex abstractions. Do not introduce LangChain, LiteLLM, or a broad LLM framework.
2. Use official, maintained provider Python SDKs when suitable. Add a narrow `httpx` adapter only where no suitable SDK is confirmed.
3. Keep provider-specific request formatting/parsing in adapter modules. Keep task definitions, validation, execution scheduling, persistence, and result normalization provider-neutral.
4. Keep prompt rendering separate from provider submission. Never accept arbitrary user-supplied JSON API request bodies.
5. Model all public configuration, tasks, and outputs with typed, documented schemas. Reject unknown or incompatible settings with actionable errors.
6. Preserve stable item, trait, pair, and attempt IDs. Do not assume provider batch results arrive in request order.
7. Never silently truncate text or exemplars, collapse categories, switch providers/models/priorities, or rescore failed completions.
8. Batch submissions must be recoverable and duplicate-safe: journal local intent, record remote IDs, and reconcile ambiguous submissions before retry.
9. Capture immutable run manifests, exact rendered prompts, raw responses, and provenance by default, with a documented privacy opt-out. Never persist API keys in manifests, raw logs, fixtures, or examples.
10. Use mocked, synthetic provider fixtures in all standard tests and CI. Development agents need separate authorization and bounded expenditure for real API tests, and must use only approved credential sources.
11. Treat model catalogs as informative and capability-tested, not hardcoded allowlists. Unknown model IDs may be passed to providers subject to validation.
12. Python>=3.11; support Linux, Windows, macOS; keep the core pure Python.
13. After cutover, hosted Standard verification supplies the full Standard result for ordinary PRs. Use focused local tests during development and the local Standard command for reproduction or troubleshooting. Run additional R, native platform or isolated resource checks for affected contracts outside Standard. Record results and any applicable checks still pending.
14. Implement one milestone at a time; avoid speculative features and unnecessary dependencies. Update tests and user documentation alongside every behavioral change.
15. Use SemVer once public packages are published. Version schemas and record backward-incompatible changes.
16. Verify changed schemas, normalized results, exports, execution services and CLI contracts consumed by R with deterministic Python-generated outputs and actual R/jsonlite. Preserve IDs, original and presented order, outcomes, attempts, scores, complete probability mappings, provenance, missing values and leading zeros.

## Validation workflow

- Start with ordinary pytest discovery without coverage. Use bounded xdist
  for ordinary tests on Pop!_OS and a separate single-process serial lane.
- The required Linux/Python 3.11 Standard job reports one aggregate
  branch-enabled coverage result with an 85% floor. Run Extended CI weekly and
  before releases, and run relevant R, native platform and resource checks when
  the contract changes. See the [verification policy](docs/ci-optimization.md).
- Preserve cold SDK isolation, real child-process tests, provider/security and
  scientific assertions, immutable historical fixtures, resource thresholds and
  fixture deadlines. Keep resource checks isolated as described in
  [local verification](docs/local-ci.md).
- Use synthetic offline provider fixtures. Follow the
  [testing guide](docs/testing-guide.md) for `serial`, `resource`, `r_interop`
  and `smoke`.

## Proposed tools

- Build: `pyproject.toml` + Hatchling; development: `uv`.
- Configuration: Pydantic 2 and `yaml.safe_load` with strict validation.
- Templates: Jinja2 `SandboxedEnvironment` with `StrictUndefined` and an explicitly limited context; no arbitrary Python execution.
- CLI: Typer; concurrency: stdlib `asyncio` and provider SDKs; SQLite metadata and JSONL/CSV outputs (optional Parquet).
- Tests/quality: pytest, pytest-cov, pytest-asyncio, Ruff and Pyright; GitHub Actions.
- FastAPI is a committed, late Milestone 7 deliverable, but is packaged as an optional `[api]` extra. Keep HTTP thin and backed by existing Python services; local loopback only, with no public network or multi-user support in this milestone.

## R integration architecture

Keep JudgmentLLM standalone: Python library plus CLI, with canonical JSONL and documented R-compatible CSV as the primary cross-language contracts. R invokes whole task groups/runs/batches through the CLI, normally using `processx`; do not launch Python for each judgment. The thin `rubricLLM` R interface is a functional Milestone 6 deliverable, and `reticulate` is optional and secondary. `pairwiseLLM` consumes comparison files without embedded Python; statistical modeling stays in R. Ordinary R workflows require no HTTP server; optional local FastAPI remains the committed Milestone 7 deliverable. Keep pairwiseLLM optional for standard CI until Milestone 6; required baseline probability/mapping checks use jsonlite. Environment setup may install test dependencies, but interoperability test execution itself must remain offline and credential-free.

## Scope boundaries

No continuous-scoring scales; ordinal categories only. No statistical Bradley-Terry fitting, adaptive pair selection, linking, or rubric calibration in the Python core (these remain in `pairwiseLLM`). No general multi-user server, web application, desktop UI, arbitrary JSON pass-through, or remote public HTTP deployment. Local FastAPI belongs in Milestone 7, not earlier milestones.

## Managed execution authority

Read [the managed authority contract](docs/managed-authority.md) before
changing new-store preparation, execution, recovery, exports or R selectors.
Use JudgmentLLM's shared authority connection, lock, checked commit, capacity
and recovery boundaries. Providers and R clients must not open active
managed SQLite files, alter journal settings or use visible staged data as
dispatch authority. Preserve historical readers and original-store checks.
Admit runtime and local filesystem profiles with the native fault, recovery,
publication and equivalence suite. Prefer bounded version and tested capability
requirements. Startup probes identify compatible installations for a vetted
profile. Preserve the exact qualified distribution as a supported fallback.
Both R packages must discover a trusted, compatible backend and give actionable
setup diagnostics. Record actual runtime and payload provenance internally.
Verify cross-profile read-only access separately from permission to continue an
existing original run. Verify detached research data by its pinned receipt and
keep archive verification independent of the active catalog. Retain checked
operation capacity through settlement of the whole operation, including all
members and source cursors for a native Batch job.

Keep ordinary storage forecasts advisory. Expose retained growth, peak
additional bytes and available bytes through existing preparation and
inspection interfaces. Do not use future-result reservations or an estimated
peak as a filesystem admission threshold. Require durable checked intent and
validated imminent writes at their actual destinations. Report observed
allocation failures and recover through the original saved run. Preserve
checked receipts, uncertain operations and immutable cuts. Qualify allocation
failure and recovery separately from an injected forecast shortage.

## Public API governance

The names in `docs/cli-spec.md` and `docs/data-contracts.md` are draft contracts. Introduce or change public names deliberately, with tests and doc updates; do not silently diverge from the approved design.

### Ordinary provider execution

[Public execution and capability support](docs/public-execution.md) governs
Python, CLI and both installed R integrations. Explicit invocation of a
supported public scoring, launch, submission or eligible continuation function
expresses user intent. Normal provider credentials suffice for supported API-key
routes. Keep planning, validation, preview, local status and reopening offline.

Describe capability by provider API, endpoint, mode, supported schema
constructs and applicable controls. Preserve the exact requested model on the
wire. A new identifier on a compatible provider contract needs no
model-specific qualification entry. Distinguish known incompatibility,
unsupported projection, provider entitlement and missing study evidence. Use
SDK shape validation for compatible requests and label model-specific support
as unverified unless documented or observed. Keep omitted settings omitted.
Reuse support across valid scientific inputs. Keep
scientific admission, study qualification, development-agent permissions and
experimental qualification distinct. Never require a developer grant or billing
attestation for ordinary supported execution. Preserve optional enforceable
limits, preparation identity, credential continuity and duplicate-safe recovery.

Keep native Batch job sizing, local operation bounds and remote queue
capacity independent. Ordinary routes use provider acceptance when queue
capacity is omitted. Honor selected limits and preserve historical seals.
Reserve uncertain operations until authoritative evidence resolves them.

Implement the complete public researcher workflow in both R integrations.
Prefer actual installed public R requests for researcher-facing live acceptance.
Use experimental qualification only for its reviewed scope. Once a capability is
admitted for ordinary use, expose it through the normal public interfaces.

### Progress and deadlines

Instrument ordinary work that can take around 15 seconds in realistic use.
Send prompt phase changes and useful counts or heartbeats around every 15
seconds. Keep progress off machine-readable stdout. Use the existing event
transport and verify messages arrive before the operation returns. Keep
internal liveness and safe recovery independent of console verbosity. Preserve
provider request deadlines, polling windows and caller-selected overall limits
as separate controls. Avoid arbitrary wall limits on long local operations.
Omitting an overall deadline leaves ordinary execution uncapped. Apply an
explicit elapsed budget from entry through verification and dispatch.
Distinguish a local interruption from remote expiry or retry eligibility.

## Verified native Batch retry

A scientific retry is one distinct, potentially paid physical attempt under
the original saved-run authority. For verified terminal members, OpenAI
Responses expiry, Anthropic Messages expiry and Gemini Developer File Batch
RPC code 14 are eligible for explicit selection and saved opt-in automatic
retry. Typed eligible Anthropic server errors and Gemini RPC code 13 are
explicit-only. Automatic retry is off by default. The one-additional-attempt
ceiling is shared by both paths. Allow one active operation per saved run and
sequential disjoint selections with existing job concurrency.

Verify original manifest, store, credential and scope, accepted job, settled
source, member receipt and exact scientific and group membership. Never
repeat successes, partially successful groups, missing or disputed evidence,
or uncertain upload/create/cache operations. Register selection, attempt,
wire and cache generation durably before forwarding. Resume the same
operation on interruption. Collection and verified reopening never dispatch.
Preserve historical authority, immutable original cuts, per-attempt usage and
once-only cache resource accounting. Explicit retry of qualifying existing G2
Gemini V20 runs requires the checked operation-specific additive binding.
Their automatic policy stays off. Vertex, ordinary live and native Decisions
retain their separate gates.

Exercise installed ordinary CLI and both R workflows with bounded selectors,
synthetic offline evidence and exact source review. Keep authentic live replay
evidence separate. This contract grants no authority for paid tests,
credential access or provider calls.
