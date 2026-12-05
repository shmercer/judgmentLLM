# Assess synthetic responses with OpenAI

## PR C production Decisions addition

[Native OpenAI Decisions](openai-decisions.md) now uses the ordinary V4 installed
Python/CLI lifecycle with official SDK 3.42.1. PR #64 merged after offline
acceptance, and the maintainer confirmed a bounded `gpt-6-luna` smoke. See the
[native Decisions evidence](../README.md#native-decisions) for the OpenAI, Jev
and Gemini scopes.


**Current assessment contract:** new preparations use [presentation revision 2](renderer-revision-2.md), including positional CJ aliases. Historical native evidence
remains scoped to revision 1. New `auto` requests use text until separately
qualified for revision 2; explicit `native` and strict unknown `auto` fail before
submission. Historical sealed requests keep their original commitments.

JudgmentLLM requires Python 3.11 or newer on Linux, macOS or Windows. Phase 5A
implements OpenAI Responses and Chat Completions. Serving-model qualification is
separate: this implementation does not claim that every model accepts every
parameter or native JSON Schema.

**New OpenAI Responses and Chat Completions runs require explicit
`schema_version: 3`, including text-only runs.** OpenAI Decisions uses V4.
Historical V1/V2 configurations keep their original offline
behavior and cannot execute through the production adapters. The sealed manifest
identifies the production protocol separately from the configuration version.

Install the optional provider SDK in your virtual environment:

```bash
pip install 'judgmentllm[openai]'
judgmentllm --help
```

The package has not yet been published to PyPI by this workstream. Until an alpha
is published, install the reviewed wheel with its `[openai]` extra. Installing,
importing and displaying help do not contact OpenAI.

Set `OPENAI_API_KEY` in the current process using your operating system's secure
credential tooling. On macOS/Linux, an interactive Bash prompt avoids putting the
key in shell history:

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY; export OPENAI_API_KEY; printf '\n'
```

For PowerShell, read a secure value and expose it only to this process:

```powershell
$secureKey = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $secureKey).Password
```

Keep keys out of YAML, source files and command arguments. JudgmentLLM reads only
its documented environment source; it does not load `.env`. `auth status` checks
configuration offline. Explicit `auth verify --provider openai` and
`providers models --provider openai` contact the protected models-list endpoint
without generating assessments. Authentication acceptance or model visibility
establishes neither generative endpoint eligibility nor native-schema support.

The repository includes complete synthetic examples in
[examples/openai](../examples/openai/). Copy this directory to your own working
folder. Replace `YOUR_EXACT_MODEL` in the configuration with the exact model you
intend to use. Review its endpoint, output-token and pricing documentation.
For new OFF requests, the currently covered exact model scopes are `gpt-6-luna`
and `gpt-6.1-terra`, with pinned OpenAI SDK 3.42.1 on each endpoint. Unlisted or
older models fail before submission until their OFF control is verified.
`endpoint: responses` selects Responses; `endpoint: chat.completions` selects Chat.
No automatic model or endpoint substitution occurs.

## Preview and score

These commands are offline and do not incur inference charges:

```bash
judgmentllm validate --config examples/openai/rubric.yaml --json
judgmentllm plan --config examples/openai/rubric.yaml --json
judgmentllm templates preview --config examples/openai/rubric.yaml --item-id 001 --trait 01
```

The example uses a three-category ordinal rubric with numeric values 1, 3 and 8.
A generated category is stored with its coded numeric value. It does not create
probabilities or an expected score. The pairwise example makes a forced choice
between the two original item IDs.

**The following run commands submit billable OpenAI requests.** Review the exact
prompt, model, requested output limit and account pricing before executing them:

```bash
judgmentllm run --config examples/openai/rubric.yaml --store ./openai-runs --json
judgmentllm run --config examples/openai/pairwise.yaml --store ./openai-runs --json
```

Record each returned run ID. Inspect and export without making provider calls:

```bash
judgmentllm runs status --run RUN_ID --store ./openai-runs --json
judgmentllm results export --run RUN_ID --store ./openai-runs --format jsonl --json
judgmentllm results export --run RUN_ID --store ./openai-runs --format csv --view r --json
```

The same services are available in Python:

```python
from judgmentllm import export_run_results, get_run, run_live

summary = run_live("examples/openai/rubric.yaml", store="./openai-runs")
status = get_run(summary.run_id, store="./openai-runs")
exported = export_run_results(summary.run_id, store="./openai-runs", format="jsonl")
```

Use the asynchronous `arun_live` counterpart inside an active event loop.

## Output modes, interruptions and privacy

`prompt.structured_output: text` supplies complete output instructions and performs
strict local assessment validation. `native` additionally requires sufficient
controlled evidence for the exact endpoint, model, SDK/API scope and features.
`auto` selects native only when eligible; unknown scopes follow the existing text
and strict-capability policy. Unknown is an explicit condition, and
`strict_capabilities: true` can reject unresolved controls. Credential presence,
model names and caller-supplied evidence never create native support. The initial
trusted registry contains no live-qualified models; ordinary native mode remains
unavailable until exact-scope records pass deliberate review. `auto` therefore
uses text for unqualified scopes when the policy permits it.

Output limits map to `max_output_tokens` on Responses and
`max_completion_tokens` on Chat. Omitted temperature/top-p controls stay omitted.
Unsupported requested settings fail rather than being silently removed. Each
assessment uses one nonstreaming SDK call with bounded timeouts and zero SDK
retries. Invalid JSON, duplicate keys, incorrect categories, refusals and truncated
outputs remain failed attempts. JudgmentLLM does not repair or automatically rescore
these completions.

After an interruption, use the original configuration and run ID:

```bash
judgmentllm resume --run RUN_ID --store ./openai-runs --config examples/openai/rubric.yaml --json
```

Resume can submit untouched prepared work, so it can incur charges. It never
replaces a submission whose acceptance is uncertain. Both endpoints initially use
`store=false`; do not expect server retrieval. Trustworthy retained response
evidence can be normalized after a restart. If that evidence is unavailable,
status remains unresolved. A handled worker failure preserves available responses
and known invocation evidence where storage remains writable, while retaining the
original failure. Preserve the original store and inspect the recorded status
before authorizing any explicit new attempt.

Keep the SQLite runtime store on a local disk. On Windows, choose a short store
and qualification directory, such as `C:\jllm`, to leave room for immutable
artifact paths under the platform path limit. Full capture retains prompts,
nonsecret request bodies and sanitized responses locally. Minimal capture omits
these bodies but retains normalized results, which may include requested
explanations. Provider reasoning requires separate authorization and is excluded
from ordinary capture. `store=false` controls the API storage option; consult
OpenAI's current account-specific data policies for its broader handling of data.
Usage is reported once per physical request. Cache and reasoning counters overlap
with their documented parent counters and must not be added again. Unknown usage
or costs remain unknown. New runs default to `cache_policy: off` and send
`prompt_cache_options: {"mode":"explicit"}` without breakpoints on supported exact
routes. Older/unknown routes fail safely; sealed historical runs retain their
original controls. See [cache policy and migration](prompt-caching.md).

If an extra or key is missing, install `[openai]` or configure `OPENAI_API_KEY`.
For rejected parameters, review exact-model documentation and change the next
run's configuration deliberately. For native-admission errors, use text mode or
wait for reviewed exact-scope qualification. Preserve unresolved runs and their
evidence; a timeout does not prove that OpenAI rejected the request.

## Inspect retained assessment output offline

An accepted provider response can still fail local assessment validation. New
OpenAI observations record a separate version-1 assessment diagnostic with safe
component metadata, exact byte length/hash when available, and a fixed parser
code. Syntax errors, duplicate keys, wrong root types and category/trait/winner
errors remain distinct; provider completion, refusal and truncation are recorded
separately from local parser validity. Nothing repairs output or creates a
successful judgment from a diagnostic.

Full capture retains the exact recognized assessment-text component, including
invalid JSON or categories, as protected **unvalidated model output**. This
diagnostic component has a separate 1 MiB limit; exceeding it withholds that
component from the diagnostic without truncation. Minimal capture keeps metadata
and hash/length only. This does not relax safe-field checks for retaining a whole provider envelope or
permit reasoning, tool payloads or unknown provider fields into assessment text.
The existing full-capture rule can still retain a separately proven-safe whole
envelope within the unchanged 8 MiB HTTP bound.

Inspection reads existing evidence without credentials, provider requests or
resubmission. Metadata is the default:

```python
from judgmentllm.assessment_inspection import inspect_assessment_output

inspection = inspect_assessment_output(
    "RUN_ID", "OBSERVATION_ID", store="./openai-runs"
)
metadata = inspection.model_dump(mode="json")
# Explicitly request protected bytes only when reviewing their content locally.
review = inspect_assessment_output(
    "RUN_ID", "OBSERVATION_ID", store="./openai-runs", include_text=True
)
```

`review.output_text` is bytes or `None`; it is excluded from representations and
serialization, so this example displays no generated text. Treat those bytes as
untrusted data. Minimal capture never returns text. Historical receipts lacking
the new diagnostic return `diagnostic=None`; omitted historical text cannot be
reconstructed. Assessment diagnostics do not appear in normalized JSONL/CSV or
R audit columns and do not grant retry, scoring or qualification authority.

## Qualification is separately authorized

Ordinary tests and CI never call OpenAI. The repository harness
`scripts/qualify_openai.py` has three explicit stages: `plan`, `execute`, and
read-only `report`. Planning writes eight exact synthetic request commitments:
rubric and forced-choice pairwise, each in text/native mode on both endpoints.
It requires an explicit model, reviewed context/pricing profile, output limit,
request cap, overall token/spending caps and a dedicated new evidence directory.

The budget conservatively reserves the complete documented model context as
possible input plus each output bound. It assumes the cited ordinary input/output
rates without cache discounts. It is an estimated ceiling under those rates;
account terms, pricing changes and taxes can differ.

After exact-head offline qualification and PR review, the reviewer must separately
authorize the source commit and plan digest before the billable `execute` stage.
The shared ledger consumes each planned request at most once. New version-2 plans
bind physical identities to the source commit; historical version-1 plans remain
reportable and cannot execute through the new executor. A completed provider
response with a fully recorded complete or invalid assessment may advance to the next already planned case only when every durable
identity, diagnostic and result check passes. Refusal, truncation, provider
failure, uncertain acceptance or incomplete local durability stops execution.
Continuation never adds replacement calls; reports cannot promote their own
model-support status.
Reports distinguish accepted, rejected and unresolved requests from completion
status and local assessment validity. Missing acknowledgment never proves rejection.
A successful sample qualifies only its independently reviewed exact feature scope.
No live calls are authorized by this guide or by approval to implement the adapter.


Qualification reports expose a safe `case_status` for every planned request:
`not_attempted`, `not_submitted`, `submitted_acceptance_unresolved`,
`provider_rejected_request`, `provider_accepted_no_usable_observation`,
`provider_completed_assessment_valid`, `provider_completed_assessment_invalid`,
`provider_refused`, `provider_truncated_output`, or `evidence_integrity_failure`.
`matrix_execution_complete` requires all eight completed provider observations and
terminal valid or invalid assessments; `all_assessments_valid` requires eight valid
assessments. The separate `valid_assessment_count` and `invalid_assessment_count`
make a completed matrix of invalid outputs explicit. These facts never establish
reviewed live qualification automatically.

Current service-tier configuration, historical compatibility, account-scoped
qualification and served-tier evidence are documented in [service tiers](service-tiers.md).


## Generative native Batch (M5 PR3)

Responses and Chat Completions have separate native Batch adapter scopes. Use V3 `batch_native`, with cache OFF by default, no tier and no bulk limits. Native output authority remains unqualified. SDK 3.42.1 is checked before credentials/wire work. Exact per-row bodies include `store=false`. Batch Files still have provider retention and explicit 30-day expiry. [Limits, no-resubmission recovery, privacy and later live gates](native-batch.md#openai-generative-batch-m5-pr3).

### Responses native schema study slice

For rubric scoring on exact `gpt-6-luna` or `gpt-6.1-terra`, set
`prompt.structured_output: native` and
`prompt.native_mechanism: openai.responses.text.format`. `templates preview`
and `batch prepare` use the same strict Responses `text.format` JSON Schema
projection. Unsupported projections fail without falling back to text.
JudgmentLLM still checks complete trait membership, category strings, and
required explanations locally.

The offline fixture uses the original #39 rubric and synthetic essay for all
12 traits grouped and independent, each with scores only or score plus a
one-sentence explanation. It verifies 26 physical requests per model, with
reasoning effort, temperature and top-p omitted. It compares the exact prompts,
canonical schemas and native request projections to the archived previews and
uses the existing OFF wire control for the synthetic run. OFF remains an open
study qualification decision under [#57](https://github.com/shmercer/judgmentllm/issues/57).

The installed synthetic lifecycle exercises the existing OpenAI Batch controls,
including recovery of the original job after a lost create acknowledgment,
keyed partial collection and one usage observation per physical request.
Provider serving eligibility, enforcement, and live qualification remain open.

Both exact Responses models also support offline explicit-cache preparation
with the study breakpoint after the native output instructions. Revision-3
Batch seals require separate qualification before remote control.
[Explicit-cache preparation](prompt-caching.md#openai-responses-native-batch-preparation)
