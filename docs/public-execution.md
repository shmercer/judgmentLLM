# Public execution and delegated qualification

An explicit user invocation of scoring, start, submit or an eligible resume
expresses execution intent on a supported route. The same rule applies to
scripts, public Python, the installed CLI and R callers of that CLI.
Configured credentials select the provider account. Validation, planning,
preview, preparation, local status and export are offline. A remote status
refresh or collection is an explicit read of existing provider work.

For installed researcher workflows, see [the public R execution guide](study-handoff/public-r-execution.md).

A reviewed native production profile can admit a specific assessment shape on
the route's ordinary default service with the tier and account label omitted.
The exact feature set and separate generation-control checks still apply.
Explicit tiers retain the applicable reviewed account and service checks.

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
[Preparation and handoff commands](cli-spec.md#grouped-decisions-rubric-preparation)

## Execution gates by route

| Route | Current public boundary |
| --- | --- |
| Ordinary generative live and managed bulk-live | `run` and eligible `resume` use the configured credential on supported V3 routes. The saved original-only V3 workflow also supports explicit `runs start` with the saved local seal. A private credential commitment protects continuation of untouched originals. Route, SDK, model feature, tier, cache and schema checks still apply. Evidence for a particular native feature remains a capability requirement. |
| OpenAI Decisions V4 | Ordinary `run` supports single and grouped requests in live and managed bulk-live. Prepared rubric runs in either grouping mode use `runs start` or eligible `resume`. The existing bound grouped comparative workflow uses its exact caller-supplied seal. Decisions native Batch and unverified options such as strict context admission remain unsupported. |
| Gemini Developer Decisions V4 | Ordinary live and managed bulk-live use the route's existing capabilities. Prepared `gemini-decision-1` rubric runs in either grouping mode can start and recover in their original store using the caller-supplied preparation seal. In the original store on supported Linux filesystems, they can publish and reopen a verified settled result cut without credentials. |
| TypeSafe Jev | Ordinary live and managed bulk-live use the route's existing capabilities. Bound `jev-1.14.0` rubric runs in either grouping mode and comparative runs with explicit pair presentations use the caller-supplied preparation seal to start and recover in the original store. Bound Choice supports grouped live, independent live and independent managed bulk-live. On supported Linux filesystems these runs can publish and reopen a verified settled cut without credentials. |
| Managed bulk-live limits | The optional `requests_per_minute` cap is enforced against durable physical sends, including across restart. Production token limits fail closed without a supported token bound. OpenAI Decisions reports provider usage when available and has no enforceable monetary cap. |
| Generic OpenAI generative Batch V13 | Supported Responses and Chat Completions configurations already expose public submit and eligible resume. The uploaded bytes, original job and result-source roles govern recovery. Explicit-cache Batch remote controls remain unsupported. |
| Sealed OpenAI Responses study Batch V13 | The existing direct-rubric environment and keyring runners retain their one-job approvals. Comparative first submission is gated on the keyring runner and a budget issuer that is unavailable in ordinary installations. Comparative collection is receipt-backed and uses the original credential binding. |
| Anthropic Messages Batch V14 | Ordinary submit and original-job collection cover the [single-member Haiku 5.5 rubric scope](native-batch.md#ordinary-haiku-submission-and-collection) and the [bounded Sonnet 5.5 direct rubric scope](native-batch.md#ordinary-sonnet-submission-and-collection). The scoped study fixture requires its original admission, credential binding and receipts. A lost create acknowledgment without an authoritative receipt stays unresolved. |
| Gemini Developer generative Batch | V15 is offline preparation. V16 seals the Developer lifecycle and has an existing keyring approval path for eligible rubric runs. Comparative V16 stays offline. Remote cancellation and scientific retry are unavailable. |
| Managed research-package native Batch | The reviewed managed runtime exposes ordinary submit and eligible continuation for the sealed cache-off Responses and Messages cases and the original Gemini Developer V20 cases. Each controller verifies its own supported route, model, settings, original content, identity and credential. The Gemini Developer seal binds the original File and Operation lifecycle to its local preparation. Historical V13–V16 approvals remain in their original scopes. |
| Vertex native Batch and Decisions native Batch | No public execution route. A live adapter or a preparation fixture supplies no Batch capability. |

Recovery continues from the original durable attempts and receipts. A
completed judgment or a send whose acceptance is uncertain cannot be sent
again by repeating start or resume. OpenAI Decisions explicit subset retries
fail closed in both modes because the adapter cannot verify continuity with
the original provider account. A new invocation of ordinary scoring on a
fresh run is a separate run. Preserve full/minimal capture and count usage
once per physical invocation. The route guides describe evidence, diagnostics
and recovery in detail. [Decisions](openai-decisions.md) ·
[Native Batch](native-batch.md)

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
[Study qualification](study-qualification.md#qualification-and-installed-r-acceptance) ·
[R pin and study handoff](rubricllm-study-handoff.md)
