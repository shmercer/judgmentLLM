# Prompt caching

New rubric and comparative-judgment runs default to `execution.cache_policy: off`.
The explicit option uses semantic breakpoints on supported native OpenAI
Responses and Anthropic Messages requests. Gemini Developer GenerateContent
uses a run-owned named cache at one semantic boundary per request. The
ordinary public commands use configured credentials and execution intent.
[Issue #57](https://github.com/shmercer/judgmentllm/issues/57)

The [study qualification specification](study-qualification.md#prompt-caching-qualification)
requires assessing caching for the exact study modes and prompts, then
qualifying eligible, economically beneficial combinations or documenting
their OFF disposition.

```yaml
execution:
  cache_policy: "off"
```

| Provider | Meaning of OFF for a new run |
|---|---|
| OpenAI Responses / Chat Completions | Commit and serialize `prompt_cache_options: {"mode":"explicit"}` with no `prompt_cache_breakpoint`. The adapter validates the endpoint and SDK wire contract. Exact model identifiers reach the provider, which can reject unsupported settings or unavailable identifiers. |
| Anthropic Messages | Omit `cache_control`; no application-requested cache writes. |
| Gemini Developer | Omit explicit `cached_content`. Provider-managed implicit caching cannot be disabled; preflight reports this limitation as a warning, including in strict mode. |
| Vertex | Omit application-managed cache controls; this change establishes no provider-level disable guarantee. |
| Mock | Synthetic, uncached execution. |

OpenAI's wire value `mode: explicit` means **only explicit breakpoints may cache**.
With zero breakpoints it disables prompt-cache reads and writes while preserving
the prompt text and output schema. The supported controls are documented in the
[OpenAI caching guide](https://developers.openai.com/api/docs/guides/prompt-caching),
[Responses reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
and [Chat reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
Production qualification requires separate evidence. The operator's two
exploratory Responses requests document the earlier OFF work.
[Issue #56](https://github.com/shmercer/judgmentllm/issues/56)

Cache reads use the cached-input rate. New writes are charged even when there
is no later hit. The 2026-11-14 OpenAI documentation listed writes at 1.25 times
ordinary input for this default retention scope. The remaining input tokens
use the ordinary input rate. Apply only qualified model and tier rates to
complete, consistent provider counters. [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
Gemini may still report cached reads under OFF. The separate
[Issue #39 study](https://github.com/shmercer/judgmentllm/issues/39) keeps its
original evidence and authorizations; this change authorizes no provider calls.

Usage stays once per physical observation in existing evidence and study exports.
OpenAI's reported `input_tokens_details.cache_write_tokens` (Responses) and
`prompt_tokens_details.cache_write_tokens` (Chat) map to `cache_write_tokens` under
usage semantics 2; read counters retain their documented parent overlap. Zero
stays zero, missing stays null, and neither counts nor costs are inferred.
Assessment/result schemas and normalized CSV/R columns remain unchanged.

## Explicit semantic breakpoints

Use RunSpec V3 and `prompt.cache_breakpoints` on a supported Responses or
Messages native structured-output route. `validate`, `plan` and previews
compile original intent offline. On Messages, `prompt.anthropic_cache_ttl`
selects `5m` or `1h`, with `5m` as the default. Batch execution uses ordinary
managed prepare, submit and collect with the original job identity. Older
offline-only preparations retain their inspection scope. Provider-reported
cache use, actual charge evidence and study qualification remain distinct.

```yaml
schema_version: 3
provider: openai
endpoint: responses
model: gpt-6-luna
execution:
  mode: live
  cache_policy: explicit
prompt:
  structured_output: native
  native_mechanism: openai.responses.text.format
  cache_breakpoints:
    - after: assessment
    - after: exemplar
      exemplar_id: reference-example
```

Choose one to four ordered boundaries. `assessment` cuts after the protected
rubric or comparison criterion. `exemplar` cuts after a named configured
exemplar, including its annotations and metadata. `output_instructions` cuts
after the protected native output instructions. The final rendered order governs
validity. Inspect static rubric, template and exemplar text, IDs, annotations and
metadata for approved reusable content before opting in. A scored exemplar can
itself contain sensitive student writing, identifiers, grades or personal
details. Review the complete reusable prefix, including exemplar text,
annotations and template boilerplate. Use approved, de-identified or synthetic
material where appropriate. Use OFF when approval to cache that material is
missing. Changing assessment inputs are structurally protected and appear
after the final marker. A branch-dependent hook, advanced
template or misplaced marker fails locally. The matching native schema, role
and concatenated UTF-8 prompt are preserved.

The candidate omits retention overrides and uses the documented 30-minute default
minimum. The provider controls actual retention and eligibility. Confirm provider
retention, account scope and permitted capture before any future live
qualification. [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)

### OpenAI Responses native Batch preparation

RunSpec V3 supports explicit-cache preparation on compatible Responses
models with the adopted OpenAI SDK. An ordinary managed run can submit the
sealed Batch and collect its original jobs.
Use `execution.mode: batch_native`, `execution.cache_policy: explicit`,
`prompt.structured_output: native`, and
`prompt.native_mechanism: openai.responses.text.format`. Omit the requested
tier. The same ordered semantic selectors apply to grouped and independent
rubric requests and to independent forced-choice comparisons. Every configured
marker must resolve in every prepared request before any changing writing.
Existing Batch native output and control restrictions still apply.

```yaml
prompt:
  structured_output: native
  native_mechanism: openai.responses.text.format
  cache_breakpoints:
    - after: output_instructions
```

`batch prepare` seals the full original prompt and exact keyed JSONL. The
native output schema and concatenated prompt match OFF. The 1,024 visible-token
minimum is a cache eligibility check. An unavailable or short local estimate
does not establish a hit or invalidate an otherwise admissible request.
Study evidence and provider-reported cache activity are recorded separately
from ordinary Batch admission.

Across two synthetic essays per condition on both models, the grouped #39
fixture shares a 7,042-byte marked prefix for scores only and a 7,319-byte
marked prefix for scores and explanations. The fixture omits reasoning effort,
temperature and top-p. These UTF-8 lengths establish the split. Batch token
eligibility, cache activity and economics require separate evidence.

### Anthropic Messages native Batch preparation

Use a compatible model on Messages with
`execution.mode: batch_native`, `execution.cache_policy: explicit`,
`prompt.structured_output: native`, and
`prompt.native_mechanism: anthropic.messages.output_config.format`. The exact
SDK probe uses Anthropic 2.3.0, httpx2 2.16.0 and API version 2026-10-21.
Selected cumulative text boundaries carry ephemeral block annotations. The
student suffix is unmarked. The native format, eligible generation controls
and provider defaults retain their existing behavior.

OpenAI Responses live and managed bulk-live and Anthropic Messages native
Batch preparation can validate the SDK fields for requested reasoning
alongside explicit caching. For a compatible new model without documented
reasoning behavior, the reported validation is limited to the SDK wire
shape. Known incompatibilities still fail validation. Cache eligibility,
scientific projection, and the selected Batch route's dispatch requirements
remain independent checks.

```yaml
prompt:
  structured_output: native
  native_mechanism: anthropic.messages.output_config.format
  anthropic_cache_ttl: "1h"
  cache_breakpoints:
    - after: assessment
    - after: output_instructions
```

Use `"5m"` (the default) or `"1h"` for all markers in one run. Both models
document a 512-token eligibility floor. Below-floor prompts can still run
without caching. The one-hour class can help when native Batch processing
spans more than five minutes. Scheduling and cache reuse are best effort.
Preparation never adds a prewarming call or changes the Batch schedule.
[Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing#using-prompt-caching-with-message-batches) ·
[Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#cache-limitations)

Compare each exact full-prefix cohort against OFF. As an illustration, for
Sonnet 5.5 Batch, 1,000 prefix tokens cost $0.001 uncached, $0.00125 for a
5-minute write, $0.002 for a 1-hour write, and $0.00005 for a read at the
documented rates. For one write, the 5-minute class needs one later full read
to beat OFF. The 1-hour class needs two. Haiku 5.5 has the same write
multipliers, a 0.10 read multiplier and a different base rate. The cohort
conclusion is the same for a single write. Compare actual write frequency
as well as reads. One hour can beat five minutes when a wider processing
window prevents at least one otherwise full rewrite per one-hour write in
this simplified case. Use reported usage and exact tier and prompt-length
rates to estimate costs. The offline SDK tests cover serialization and
original-job recovery. Provider usage establishes actual cache activity.
[Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing#batch-processing)

### Gemini Developer named caches

Use an original-only saved RunSpec V3, `execution.cache_policy: explicit`,
native GenerateContent, and one protected `prompt.cache_breakpoints`
boundary per request. Each distinct compatible prefix belongs to the saved
run and can serve more than one request or eligible original Batch job. The
prepared preview seals the full original prompt and identifies the reusable
prefix by digest and byte length. After a verified create acknowledgment,
the runner seals the exact suffix and bound transport bytes before sending a
request or uploading a Batch file. Prefix and suffix keep their original order.

Use `prompt.gemini_cache_ttl_seconds` to set the requested resource lifetime.
The live default is one hour. The Batch default is 26 hours, with at least
25 hours remaining at new managed upload and job creation. The provider
documents a 24-hour Batch turnaround target with variable actual timing.
The margin is an admission policy and needs representative provider evidence.
An insufficient margin stops new dispatch while the resource is still live.
A conclusively expired generation can be replaced for eligible untouched
work in the saved run. An accepted Batch file or job retains its exact binding.
If an accepted file reaches its cutoff before job creation, the shard stays
held with that original file. Cache expiry alone does not authorize another
upload or a scientific retry.
[Context caching guide](https://aistudio.google.com/docs/caching) ·
[Batch guide](https://aistudio.google.com/docs/batch-api) ·
[Batch request reference](https://aistudio.google.com/api-reference/batch-api/batch-generate-content)

Set optional `prompt.gemini_cache_max_creates` to cap resource creation intents
across every cohort and generation in the saved run. An uncertain or rejected
create consumes a slot. A usable generation remains reusable when the limit
has been reached. This limit bounds chargeable creation opportunities. The
provider's invoice determines actual currency charges. The cached prefix
must satisfy the selected model's provider minimum. Provider rejection leaves
original scoring untouched. The compiler keeps the selected prefix intact.
Ordinary Gemini Developer GenerateContent can compile a compatible model
identifier without a study qualification entry. Documented implicit-only models
fail local explicit-cache validation.

A missing original creation acknowledgment places the affected cohort on
hold with a possible unknown charge. Inspect the saved run's status in R or
via the CLI. Listing resources, reading metadata, and matching name, model
or token count cannot establish exact cached bytes or resolve this hold.
Usage reports count each confirmed resource once and keep the observed prefix
tokens, estimated storage token-seconds and actual charges as separate fields.
Apply the effective rate for the exact model and date when estimating charges.
The published Gemini 3.8 Flash rates change on January 1, 2027.
[Pricing](https://aistudio.google.com/docs/pricing)

### Exact prepared preview and privacy

Use `judgmentllm templates preview --prepared --config run.yaml --item-id 001`
or select an exact pair with `--pair-uid`. The version-1 cache object contains
each marker, its cumulative UTF-8 byte count and digest, a cohort digest,
the matching request count within the bounded preview, the effective TTL,
the route reference minimum and optional estimated tokens. A cohort binds
the marked bytes and previous boundaries, exact route, lifetime, native
format and requested generation controls, rather than just the marker name. Compare the cohort digests across
preview selections. A marker reports `multiple_cohorts` when its name
covers more than one verified cohort, which can be expected across different
traits or exemplar projections. The preview admits up to 64 requests and
counts only the inspected cohort members. Matching cohorts describe intentional
local reuse. Only provider-reported counters establish cache activity.
Anthropic token estimates remain unknown in offline preparation. OpenAI uses
only a verified optional local estimator, with no provider request.
`estimated_tokens` counts the joined prefix, and
`wire_block_estimated_tokens` sums the estimates for its separate wire blocks.
The preview reports `disagreement` when the estimates differ. If they fall
on opposite sides of the 1,024-token floor, the warning is `near_minimum`.

Review the full prepared preview in an approved environment because it can
contain student writing and reusable confidential examples. The cache
metadata contains digests and selected markers separately. Full and minimal
capture settings govern application artifacts. Review provider cache,
Batch-object and logging retention separately for the exact authorized
account and region. A cache TTL is not a deletion deadline for request
logs, uploaded Batch files or results. For example, Anthropic documents
separate asynchronous Batch storage, and OpenAI's cache lifetime is a
minimum for the scoped models. Keep OFF when you cannot approve the
provider's use of reusable content.
[Anthropic Batch data handling](https://platform.claude.com/docs/en/build-with-claude/batch-processing#data-handling) ·
[OpenAI cache data retention](https://developers.openai.com/api/docs/guides/prompt-caching#data-retention)

### Study disposition at this revision

| Model and exact endpoint | Applicable study conditions | Explicit cache disposition |
| --- | --- | --- |
| `gpt-6-luna` and `gpt-6.1-terra` · Responses native Batch | Grouped and independent rubric, eligible selected traits and exemplars, score and explanation orders, independent native winner-only comparisons | Ordinary managed projection and original-job control. A representative cache-on Batch witness remains due. |
| `claude-haiku-5-5` and `claude-sonnet-5-5` · Messages native Batch | Same task families within the existing provider-specific native schema and control scope | Ordinary five-minute and one-hour controls. Expected reuse and observed cache usage determine cohort economics. |
| `gemini-3.8-flash` and `gemini-3.5-flash-lite` · Developer native Batch | Grouped score and explanation first. Independent and comparative prefixes need their own eligibility and cost evaluation. | Candidate named-resource lifecycle. The provider enforces model-specific token floors. Batch lifetime, observed cache activity and study economics remain qualification questions. |
| `gpt-6-luna` · OpenAI Decisions in the approved ordinary and managed modes | Current native direct scoring and comparative study layouts | Ineligible with current prompts. Only shared input can carry an explicit mark. It contains the essay or ordered pair. The stable rubric or criterion lives in questions, outside the reusable prefix and token calculation. |
| `gemini-decision-1` · Gemini Decisions and `jev-1.14.0` · TypeSafe Jev Decisions | Approved native Decisions modes and shapes | No verified explicit request control in the exact route. Preserve existing requests and provider-reported usage where available. |

Keep each trait, criterion, exemplar selection, explanation form and native
schema in its own cohort whenever its verified full prefix or wire context
changes. Across the grouped archived original study, 9,750 and 10,747 are
UTF-8 byte measurements for score-only and explanation prefixes. The newer
OpenAI fixture above measures a different synthetic input. These figures
do not establish provider-visible token eligibility. Earlier OFF results
qualify only their observed combinations, and the separate scoped ordinary
OpenAI live evidence applies to the live route. Every dispatch verifies the
prepared route and its requested controls.
[Study matrix](https://github.com/shmercer/judgmentLLM/issues/112) ·
[OpenAI Decisions caching](https://developers.openai.com/api/docs/guides/decisions#reuse-shared-input-with-prompt-caching) ·
[Gemini Batch resource references](https://aistudio.google.com/docs/batch-api#technical-details)

### Historical scoped transport report and offline verification

The owner reported a standalone provider transport smoke on 2026-11-20 for
requested `gpt-6-luna` / Responses / Standard, in sealed row order 1 → 2 → 8.
All three attempts completed with HTTP200 and no stop. The reported cache counts
were:

| Row | Control | Cache writes | Cache reads |
|---|---|---|---|
| 1 | Explicit, cold | 1513 | 0 |
| 2 | Explicit, warm | 0 | 1513 |
| 8 | OFF | 0 | 0 |

The report describes two byte-identical marked prefixes for cold/warm, with only
the synthetic essay suffix changing. It reports that OFF uses the warm
concatenated text, schema and settings in one unmarked block. The owner's wire
bytes have not been independently verified. This standalone transport report
does not establish JudgmentLLM SDK integration. Exact returned model, served
tier, other usage fields and actual billing are not established by this summary.
The **1.7350344 USD reserve is not actual spend or savings**.

Separate repository tests use generic, newly generated synthetic inputs, the
merged compiler and SDK 3.42.1 with `MockTransport`. They check offline SDK byte
parity against their own compiled sealed payloads only, for a cold/warm/OFF
differential, then exercise response extraction and durable receipt/repository
replay. They do not claim byte parity with the owner's rows or successful
production submission.
Only the three cache-count pairs mirror the report; other fake usage is invented.
Production eligibility is never overridden in this test: explicit requests are
compiled as offline candidates, native OFF uses the existing qualification
candidate context, and the independent production denial remains installed.

The pinned [request type](https://github.com/openai/openai-python/blob/v3.42.1/src/openai/types/responses/response_create_params.py)
documents that `prompt_cache_options.mode="explicit"` disables the implicit
breakpoint; zero explicit markers means no prompt caching. Both compiler paths
retain this control. The pinned [usage types](https://github.com/openai/openai-python/blob/v3.42.1/src/openai/types/responses/response_usage.py)
name integer `input_tokens_details.cached_tokens`,
`input_tokens_details.cache_write_tokens` and
`output_tokens_details.reasoning_tokens`. JudgmentLLM preserves unknown counts
as null and requires strict nonnegative integers when present. Cache details
are included in input; reasoning is included in output. Neither is added again.
Repeated receipt replay adds no usage fact, and grouped trait membership does
not multiply physical usage. Invalid usage does not invalidate otherwise valid
assessment text or authorize another send.

This historical experiment kept explicit revision-3 execution denied. The
ordinary paths described above have independent control and recovery tests.
Study qualification still requires representative provider observations for
the intended route and use.

### Advisory prefix estimates

The optional `openai-cache` extra pins `tiktoken==0.14.0`. Provision the
official `o200k_base` rank file separately. Put the verified file in the
directory named by `TIKTOKEN_CACHE_DIR` under the filename
`fb374d419588a4632f3f557e76b4b70aebbca790`. Its SHA-256 is
`446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d`.
JudgmentLLM reads this file locally and leaves its lifecycle to the operator.
[Official encoding definition](https://github.com/openai/tiktoken/blob/0.14.0/tiktoken_ext/openai_public.py)
[Official rank file](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken)

Each cumulative marker reports a visible-text estimate over joined text and a
sum of per-block counts. Counts can differ at boundaries, including with Unicode.
They omit provider framing and use a proxy encoding. The provider documents a
1,024-token minimum. Estimator version 2 reports `short` when both estimates are
below 1,024 and `borderline` when they span the minimum or the smaller estimate
is 1,024 or 1,025. It reports `disagreement` when the estimates differ and
`unknown` when a count is unavailable.
These warnings leave the wire, marker placement, exit status and assessment
validity independent of the estimate, including in strict mode. Provider
eligibility, acceptance and cache activity require provider evidence.

Preview the candidate with `templates preview --config … --json` and omit
item, trait and pair selectors. The report contains ordinal coordinates, anchor
kinds, prefix sizes and hashes, estimator provenance and warning codes. Both
preview formats include `pricing_guidance` about cached reads, chargeable
writes and when cost remains unknown. The report omits the prompt, exemplar
IDs, student IDs and student text. `validate` and `plan` expose optional
marker diagnostics. The first 100 requests are shown with the total and
truncation flag.

Companion diagnostics are best effort at
`cache-advisories/<transport-commitment-sha256>.json` inside the run directory.
Publication follows the required seal or subset transaction. Missing,
unreadable, corrupt or unwritable companions have no effect on execution or
recovery. A changed physical subset gets a fresh receipt and its own structural
checks. Same-attempt recovery verifies the original sealed bytes and holds
unresolved sends for reconciliation.

Check provider-reported reads and writes per physical observation. Missing
counters remain unknown and reported zero remains zero. A native assessment
can be valid with zero or missing cache activity. A provider rejection follows
the existing failure path. Prefix warnings and cache outcomes never authorize
a replacement send. Cost remains unknown without qualified exact-scope rates
and complete, consistent usage, including read plus write at most input.

## Historical runs and old configuration files

Sealed manifests omit `cache_policy_version` under historical revision 1. New
OFF manifests and their OpenAI commitments seal revision 2. The explicit
candidate seals revision 3. Omission remains omitted when historical records are serialized. Historical
`auto` and `off` rebuild their original bodies without the new wire control;
resume and retry inherit that policy. There is no migration or cancellation of
in-flight work. Minimal capture still requires unchanged original sources.

For an **unsealed** old YAML/JSON file, replace `cache_policy: auto` with `"off"`
or omit it. New OFF runs select revision 2, including with older RunSpec schemas.
`auto` is rejected with migration guidance. Leave sealed stores,
source files, plans and digests untouched; use their stored policy when reopening.
The CLI's `resume --config` loads the verified run's original revision, including
legacy `auto`; ordinary configuration loading never enables that selection.
