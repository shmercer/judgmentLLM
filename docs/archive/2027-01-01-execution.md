> Historical reference. See the [current documentation](../../README.md) for ordinary use.

# Public execution and delegated qualification

An explicit user invocation of scoring, start, submit or an eligible resume
expresses execution intent on a supported route. The same rule applies to
scripts, public Python, the installed CLI and R callers of that CLI.
Configured credentials select the provider account. Validation, planning,
preview, preparation, local status and export are offline. A remote status
refresh or collection is an explicit read of existing provider work.

For installed researcher workflows, see [the public R execution guide](../study-handoff/public-r-execution.md).

## Capability and qualification

Use `judgmentllm capabilities --json` for the versioned public execution
contract. The features describe adapter behavior, including eligible explicit
cache projection. The backend validates each requested combination against its
provider API and SDK, then preserves the caller's model and settings on the
wire. Compatible model identifiers reuse the established route. The provider
can reject an unavailable model or entitlement. Installed wrappers defer
route validation to the backend and keep historical preparation and payload
identity checks for exact saved runs.

Ordinary Responses, Messages and GenerateContent can validate the installed
SDK's reasoning and sampling fields for a compatible model identifier.
Documented model constraints still apply where known. When the request only
has SDK shape evidence, validation reports that the provider determines
model-specific support. Omitted settings stay absent from the request.
The backend preserves separately scoped Batch feature restrictions,
scientific validation, and study evidence requirements.
The existing OpenAI Responses native comparative Batch seal supports
`gpt-6-luna` and `gpt-6.1-terra`. Preparation reports this seal restriction
before creating a run. Compatible alternate identifiers can still use
supported contracts such as the OpenAI Responses native rubric Batch route.

The ordinary OpenAI Responses Live path can use documented native output
with default service, caching off, an explicit output token cap and automatic
retry disabled. The documented contract applies to eligible rubric and
comparative requests. A saved Live original continues under its sealed
transport context, including earlier reviewed settings.

OpenAI Responses and Anthropic Messages accept semantic, opt-in cache
breakpoints with supported native output in ordinary live, managed bulk-live,
and managed native Batch. Preparation and preview remain offline. Existing
offline-only Batch seals remain inspectable. Prepare a new ordinary managed
run for provider execution under the current contract. A study qualification
entry is separate from execution admission. See [cache policy and exact
request behavior](../prompt-caching.md).

The executable checks support for the provider, endpoint, model, execution
mode, schema constructs and selected features and controls. Native projectors
and result validators check each request's rubric membership, category labels
or comparison presentations. Changes to scientific content within a supported
shape use the same capability. An explicitly requested native mechanism is
either used or rejected before dispatch.

Supported API-key workflows use normal credential discovery. Separate account
labels, billing attestations, token-count requests, grants, issuer services,
consent files and execution-enabling variables are unnecessary for ordinary
execution. A user can request an enforceable limit. The backend refuses to
execute under that limit when a required bound is unavailable. Provider-reported
usage and estimated charges have separate meanings. Missing evidence remains
unavailable.

The coordinated backend includes documented native support for these
ordinary V3 routes in `live` and `bulk_live`:

| Route and model | SDK and API | Native request field |
| --- | --- | --- |
| OpenAI Responses, GPT-6 Luna | `openai` 3.42.1, OpenAI v1 | `text.format` |
| Anthropic Messages, Claude Haiku 5.5 | `anthropic` 2.3.0, 2026-10-21 | `output_config.format` |
| Gemini Developer GenerateContent, Gemini 3.5 Flash-Lite | `google-genai` 3.5.0, v1beta | `generationConfig.responseJsonSchema` |

The candidate covers grouped score-only rubrics with two through twelve traits
and fixed forced-choice comparisons with explanations disabled, using
presentation V2, explicit native output, default service and sampling/reasoning,
and caching set to `off`. The grouped schema uses a required score array with
a union of closed objects and exact category enums. The comparative schema uses
a closed winner object with a presented-essay alias enum. Backend validation
enforces each expected score, score order and original essay mapping. Existing
schema-construct and projector size limits still apply. [OpenAI schema guide](https://developers.openai.com/api/docs/guides/structured-outputs) · [Anthropic schema guide](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Gemini schema guide](https://aistudio.google.com/docs/structured-output)

Provider model and schema documentation and exact-wire fixtures establish the
candidate capability basis. Accepted study qualification requires independent
review of actual installed public R results. Record accepted evidence in the study ledger. Acceptance of an unchanged scope
keeps the original documented capability digest so the same run can reopen. Older reviewed scopes, including explicit service and account scopes and
historical preparation identities, retain their original checks. New managed Batch runs can opt in to verified automatic retries. Explicit
retry and the opt-in share one additional physical attempt per original.
Experimental cache routes and authentic replay have separate qualification.
[Saved-run retry](../native-batch.md#saved-run-retry)

The first Pop!_OS ordinary native cases passed independent evidence review
through both installed public R packages. [Accepted case scope and receipts](../study-handoff/package-g-pop-native-evidence.md)

## Local storage planning and recovery

Supported managed workflows report an advisory estimate during preparation,
planning and exact prepared-request preview. Local status can refresh the
available space and remaining estimate. The estimate uses physical request
counts, logical task counts, prepared input sizes when available, response
settings and evidence capture. It reports additional retained and peak bytes
on the named volume. It is calibrated to short-text offline workloads.
Longer responses, held SQLite readers, concurrent runs, repeated published
cuts, separately located scratch files and backups can change actual peaks.
Plan for those files and destinations separately. APFS volumes in one container
can draw from the same free-space pool. Evaluate space at each destination
without adding shared capacity. On Windows the estimate uses space available
to the calling account, including any applicable disk quota.

A forecast shortage is informational and the requested operation proceeds
through its ordinary checks. Dispatch still needs a checked durable intent,
and known imminent local writes need space at their destination. If an
allocation fails, retain the store, free space on the reported volume, and
continue with the same saved run using the route's usual collect or resume
command. Keep any verified remote job IDs. If an acknowledgment or live
response cannot be recovered, the run retains the unproved operation for
reconciliation. Repeating an ordinary continuation cannot silently resend
that operation.

## Prepared Decisions

The first [#113 slice](https://github.com/shmercer/judgmentllm/issues/113)
applies this rule to prepared OpenAI Decisions rubric runs in `live` and
`bulk_live`, starting with the grouped #39 rubric. The ordinary scoring
entry points already accept a runnable spec. For a grouped preparation, the
original run ID and store select the committed run. The executor verifies the
local seal and original inputs before sending. A caller can supply the seal as
an additional identity check and can save a preparation identity to prove
which prepare invocation committed after a lost reply. These are local
identity checks. Execution needs the ordinary configured OpenAI credential
and does not require an issuer, consent file or interactive confirmation.

The same bound rubric workflow accepts explicit single-question scoring in
`live` and `bulk_live`. On Linux with the existing handoff filesystem support,
the original store can publish and reopen a pinned settled result and usage cut.
[Preparation and handoff commands](../cli-spec.md#grouped-decisions-rubric-preparation)

New original generative runs on writable local APFS bind the saved run to the
volume UUID and to the directory and registry file identities. The mount's
device number can change across a restart. Keep the same directory and registry
when reopening or continuing a run. APFS source files retain their volume, file
generation and exact-byte commitments across restart. File-level copies and
replaced registries fail the original-store check. Earlier APFS seals that
recorded mount device numbers still require the original assignment.

## Execution gates by route

Progress is advisory and does not change request admission, timeout, or
recovery. An interactive CLI reports phase changes and a periodic elapsed-time
message during extended work. Machine mode keeps control output on stdout and
streams the requested versioned progress frames on stderr.

| Route | Current public boundary |
| --- | --- |
| Ordinary generative live and managed bulk-live | `run` and eligible `resume` use the configured credential on supported V3 routes. `runs start` can select the original prepared run and verify its local seal. A private credential commitment protects continuation of untouched originals. Route, SDK, requested features and schema checks still apply. A compatible new model identifier can use the established contract. |
| OpenAI Decisions V4 | Ordinary `run` supports single and grouped requests in live and managed bulk-live. Prepared rubric runs in either grouping mode use `runs start` or eligible `resume`. The existing bound grouped comparative workflow uses its exact caller-supplied seal. Decisions native Batch and unverified options such as strict context admission remain unsupported. |
| Gemini Developer Decisions V4 | Ordinary live and managed bulk-live use the route's existing capabilities. Prepared `gemini-decision-1` rubric runs in either grouping mode can start and recover in their original store using the caller-supplied preparation seal. In the original store on supported Linux filesystems, they can publish and reopen a verified settled result cut without credentials. |
| TypeSafe Jev | Ordinary live and managed bulk-live use the route's existing capabilities. Bound `jev-1.14.0` rubric runs in either grouping mode and comparative runs with explicit pair presentations use the caller-supplied preparation seal to start and recover in the original store. Bound Choice supports grouped live, independent live and independent managed bulk-live. On supported Linux filesystems these runs can publish and reopen a verified settled cut without credentials. |
| Managed bulk-live limits | The optional `requests_per_minute` cap is enforced against durable physical sends, including across restart. Production token limits fail closed without a supported token bound. OpenAI Decisions reports provider usage when available and has no enforceable monetary cap. |
| Managed research-package native Batch | New Responses, Messages and Gemini Developer runs use the configured provider key and explicit public submit or eligible continuation through rubricLLM, pairwiseLLM or the CLI. Eligible routes accept explicit opt-in caching. Each controller verifies the requested settings, original content, identity and credential. One invocation can submit multiple eligible originals within its limits as the provider accepts them. Researchers can optionally select a processing allowance during preparation. [Queue and sizing settings](../native-batch.md#offline-capacity-wave-selection-issue-221) |
| Generic OpenAI generative Batch V13 | Supported Responses and Chat Completions configurations already expose public submit and eligible resume. The uploaded bytes, original job and result-source roles govern recovery. Explicit-cache Batch remote controls remain unsupported. |
| Historical sealed OpenAI Responses study Batch V13 | The direct-rubric environment and keyring runners retain their one-job approvals. Comparative first submission on this historical route requires its keyring runner and a trusted budget issuer. Comparative collection remains receipt-backed and uses the original credential binding. |
| Earlier Anthropic Messages Batch V14 scopes | Ordinary submit and original-job collection cover the [single-member Haiku 5.5 rubric scope](../native-batch.md#ordinary-haiku-submission-and-collection) and the [bounded Sonnet 5.5 direct rubric scope](../native-batch.md#ordinary-sonnet-submission-and-collection). The historical study fixture retains its original admission, credential binding and receipts. A lost create acknowledgment without an authoritative receipt stays unresolved. |
| Historical Gemini Developer generative Batch V15/V16 seals | V15 covers offline preparation. V16 has a keyring approval path for eligible rubric runs and offline comparative preparation. Remote cancellation and scientific retry are unavailable on these historical seals. New managed Developer retry uses the versioned saved-run contract. |
| Vertex native Batch and Decisions native Batch | No public execution route. A live adapter or a preparation fixture supplies no Batch capability. |

Recovery continues from the original durable attempts and receipts. A
completed judgment or a send whose acceptance is uncertain cannot be sent
again by repeating start or resume. OpenAI Decisions explicit subset retries
fail closed in both modes because the adapter cannot verify continuity with
the original provider account. A new invocation of ordinary scoring on a
fresh run is a separate run. Preserve full/minimal capture and count usage
once per physical invocation. The route guides describe evidence, diagnostics
and recovery in detail. [Decisions](../openai-decisions.md) ·
[Native Batch](../native-batch.md)

New managed generative preparations support explicit retry for verified
eligible groups with one additional physical attempt per original request.
Automatic retry defaults to off. A saved opt-in covers the verified OpenAI
Responses pacing rejection and Anthropic Messages affirmative ramp limit.
Matched terminal OpenAI Responses failures with an approved error code and
empty output are eligible for explicit retry. Gemini Developer and an
Anthropic 429 without affirmative ramp evidence currently have no eligible
live retry class. Status, inspection and result reopening remain local. An idle
managed live run can be stopped with `runs cancel`. Gemini named cache may
share one checked pre-binding successor when the original resource is too
short for the sealed dispatch window. An expired binding or exhausted
successor holds the affected dispatch.
[Managed live retry commands](../cli-spec.md#managed-v3-generative-live-retry)

Generative live and bulk-live execution summaries for Responses, Chat
Completions, Messages and Gemini Developer count accepted and uncertain
physical submissions. The input and output coverage counts reflect verified
usage records. A token total is available when every counted submission
reports that counter. Use the physical usage export to see individual
submissions and reported values when some counters are missing.

## Follow-up slices

- **OpenAI Responses Batch.** Use ordinary first-submit intent for supported
  managed study requests. Keep exact shard and upload identity, receipt-before-projection
  recovery and original credential continuity for existing approved jobs.
  Preserve existing approvals and audited budget commitments for those jobs.
  Optional public limits need an enforceable bound. Comparative remote
  cancellation, scientific retry and explicit caching need their own evidence.
- **Anthropic Messages Batch.** Qualify the supported ordinary Haiku and Sonnet
  direct and comparative lifecycles against the exact provider account in
  separately authorized walkthroughs. Intended-size acceptance needs its own evidence.
- **Gemini Developer Batch.** Use ordinary command intent for original V20
  rubric and comparative cases within their admitted shapes. Verify the exact
  File and Operation bindings in the original store. Keep V15/V16 history and
  original keyring recovery. Remote cancellation and selected-member retry
  retain their existing boundaries. Vertex remains separately scoped.
- **Installed R adoption.** Pin a reviewed, merged JudgmentLLM wheel by source
  commit and wheel hash for each supported slice. Through `processx`, exercise
  the same commands and failure categories from the installed R package.
  Verify old receipts, immutable export cuts and actual R/jsonlite decoding
  before advancing the package's supported route matrix.

Repository qualification tools continue to use their scoped grants, exact
source and account bindings, consent, deadlines and budgets for delegated
or agent-operated calls. Those grants authorize a particular qualification
activity. They are separate from ordinary installed scoring and from the
evidence required to claim study readiness.
[Study qualification](../study-qualification.md#qualification-and-installed-r-acceptance) ·
[R pin and study handoff](../rubricllm-study-handoff.md)
