# Command-line interface

An explicit execution command expresses user intent for supported routes. Set
normal provider credentials using the selected user credential source.
Validation, planning, preview, preparation, local status and reopening are
offline. The same execution contract applies to Python and both R packages.
[Public execution and capability support](public-execution.md)


## Installed backend identity

```console
judgmentllm installed-identity --json
```

Run this on the same installed executable you will use for
`results provenance --run RUN --store STORE --bundle-id BUNDLE_ID --json`.
It requires only local wheel metadata. It opens no run store and uses no
credentials or provider services.

Success returns exit `0` and a version-1 control envelope with command
`installed-identity`, status `ok`, null run fields, empty `artifacts`, and
null `error`. The [identity fields](data-contracts.md#installed-backend-identity-v1)
are in `data`. Compare the payload digest with the reviewed value and require
the named-audit protocol and audit schema version your client supports.
If identity metadata is unavailable or invalid, including in editable installs,
the command returns exit `2`, `unsupported_capability`, and empty `data`.
Treat a missing command as an unidentified backend as well.

### Managed installations and detached files

`judgmentllm installed-identity --managed --json` verifies the installed
wheel's payload and loaded native runtime. The version-1 control envelope
retains command `installed-identity`. Its `data` contains
`managed_installation_version`, `package_version`,
`package_payload_sha256`, `managed_runtime_profile_id`,
`runtime_archive_sha256` and `runtime_platform`. Compare the payload and
profile identifiers with the reviewed offline manifest.

```console
judgmentllm runs init --store NEW_LOCAL_STORE --json
judgmentllm results publish-decisions --run RUN --store STORE --snapshot --destination EXPORT --json
judgmentllm results publish-decisions --run RUN --store STORE --cut-id CUT_ID --destination EXPORT --json
judgmentllm results open-decisions --run RUN --destination EXPORT --handoff-sha256 SHA256 --json
judgmentllm results read-decisions --run RUN --destination EXPORT --handoff-sha256 SHA256 --kind results --json
judgmentllm runs storage --store STORE --json
judgmentllm runs backup --store STORE --destination BACKUP --json
judgmentllm runs verify-backup --destination BACKUP --receipt-sha256 SHA256 --json
```

Use `runs init` once to activate a new empty directory on a qualified local
volume. Use the same directory with the existing preparation, execution and
recovery commands. An existing historical store keeps its original format.

Use `--snapshot` to select a new cut in a managed store. If publication
fails after the projection seal has been committed, the error supplies its `CUT_ID`.
Use that identifier and the original store to regenerate the same export.
Save the resulting `handoff_sha256` and use it with the destination directory
to verify or read the detached research data in another session. The archive
commands separately copy and verify the whole managed catalog. Save
`data.receipt_sha256` for the detached backup verifier. Backup custody
includes retained private data from every run in the catalog.

`runs storage` reports file sizes, logical retained and unsealed content,
free space and outstanding evidence reservations for the original managed store.
`runs cancel` on an idle managed Decisions run stops local scheduling and
preserves unresolved submissions for reconciliation. `runs resume
--decisions-progress --json` reports local recovery progress on stderr.

Use `runs preparation-manifest --run RUN --store STORE --json` to regenerate the sealed
manifest projection if a local consumer's copy was lost. JudgmentLLM checks the
original managed catalog and emits the committed bytes. Managed R clients may use
`runs sync-scoring-receipts` to synchronize their scoring references before continuing.

## Grouped OpenAI Decisions preparation and start

```console
judgmentllm runs prepare --config FILE --run RUN --store STORE --json
judgmentllm results provenance --run RUN --store STORE --include-occurrences --json
judgmentllm runs start --run RUN --store STORE --preparation-seal SHA256 --json
judgmentllm runs status --run RUN --store STORE --json
```

Use a caller-selected unused run ID and an explicit local store. Preparation
requires RunSpec V4, `openai/decisions`, live pairwise assessment with explicit
`pair_presentations`, and `execution.request_grouping.mode: auto`. It seals the
original configuration and input bytes, the resolved route and settings, and
the ordered initial attempts without resolving credentials. Keep the exact run
ID, store and `data.preparation.source_manifest_sha256` from the version-1
envelope. The prepared run's `submitted` registry state means the local seal
exists. Provider disposition is reported separately by `submission_certainty`
and `decisions`.

Before starting, verify the version-5 occurrence bundle against the caller's
ordered schedule and the same seal. The bundle includes all original attempts
at zero results. Start requires the original store and seal and reopens the
original files. The store directory and SQLite registry must be the same
filesystem objects used for preparation, even at the original path. Bound
dispatch checks the store identity, originals, seal and reconstructed payload
under executor ownership before credential lookup. It uses the ordinary OpenAI
Decisions credential and transport rules and can incur charges for eligible
original attempts.

If a start envelope is lost, inspect `runs status` using the saved identity.
Repeat the same bound start to recover durable evidence and process any
untouched eligible original attempts. Ambiguous sends stay unresolved, with
unknown usage as applicable. There is no replacement run or new scientific
attempt on replay. Processing exit codes remain 0 for completion, 3 for
partial or held work, 1 for execution failure and 2 for a control validation
error. Status is a local query and can succeed for an incomplete run.

The local identity check rejects a copied store substituted at the original
path, even when the copy has the same seal. It cannot detect an in-place
rollback that preserves filesystem identities, such as restoring the contents
of the original registry file or rolling back its volume. Keep the live store
and its journal intact when reconciling an interrupted start.

An existing run ID cannot be prepared again. An unsealed preparation cannot
be started. Bound comparative runs use `runs start` for execution and recovery. The
ordinary `run` and `resume` entry points remain available for ordinary runs.
[Bound preparation contract](data-contracts.md#grouped-decisions-bound-preparation-v1)

### Recovering a lost prepare reply

```console
judgmentllm runs prepare-identity --run RUN --store STORE --json
judgmentllm runs prepare --config FILE --run RUN --store STORE --preparation-identity ID --json
judgmentllm runs preparation-proof --run RUN --store STORE --preparation-identity ID --json
```

Before launching prepare, durably save the unused string run ID, resolved store
and `data.preparation_identity` from a successful `runs prepare-identity` reply.
The command can initialize the registry. Use the saved identity for one
prepare invocation. If its reply is lost, use the read-only proof query with
the same identity. Require exit 0, envelope version 1, command
`runs preparation-proof`, status `ok`, proof version 1 and exact matches for
run ID, store and preparation identity. Use the returned
`data.source_manifest_sha256` to verify the ordered occurrence bundle before
bound start.

Missing, unsealed, conflicting or unverifiable preparations require
reconciliation. Leave them untouched. Status and schedule matches alone
cannot establish which prepare invocation was accepted. The identity has
no credential or start authority. The proof query uses no provider and
leaves the store untouched. [Proof and rollback limits](data-contracts.md#grouped-decisions-preparation-proof-v1)

### Verify the route before preparing

```console
judgmentllm plan --config FILE --preparation-binding --json
judgmentllm runs prepare --config FILE --run RUN --store STORE --preparation-identity ID --expect-provider gemini --expect-endpoint decisions --expect-config-sha256 SHA256 --json
```

For a RunSpec V4 file, the opt-in plan returns `data.preparation_binding`
with `binding_version: 1`, `provider`, `endpoint`, and `config_sha256`.
Check the provider and endpoint against the route you intend to use before
saving preparation intent. Pass your expected route and the plan's exact
digest to `runs prepare`. Supply all three expectation options together.
If the initial capture differs from the expected route or digest, prepare
returns exit `2` with category `validation` before reserving the run ID.
After that refusal, correct the configuration or expectation and prepare with
the same unused run ID and saved identity.

Source verification continues after reservation. A later source-integrity
failure returns exit `1` with category `execution` and can leave the run in
`created` without a seal. Keep the original record and inspect it with
`runs status`. Use `runs preparation-proof` with the saved identity to verify
a committed seal. A reserved run ID remains taken even when the proof reports
a missing seal. Planning uses an isolated temporary store.
[Binding fields and scope](data-contracts.md#decisions-preparation-binding-v1)

### Offline mock comparative preparation and continuation

Use a RunSpec V4 file with `task_kind: pairwise`, `provider: mock`,
`endpoint: synthetic`, a prepared `pairs` file, `execution.mode: live` and
explicit `execution.request_grouping.mode: single`. Save the identity from
`runs prepare-identity`, pass it to `runs prepare`, and verify the committed
seal with `runs preparation-proof` using the same identity. These commands
perform zero mock forwards. Save the verified seal before dispatch.

For both initial execution and explicit continuation, use
`runs start --run RUN --store STORE --preparation-seal SHA256 --json` with the
original store, run ID, seal and unchanged input files. The original schedule
and attempt identities are reused. The bound route admits only the first
physical attempt for each original request. Definitive transient nonacceptance
is recorded on that attempt. Uncertain work stays held until it can be
reconciled, and completed work is never forwarded again. For this bound route,
`runs decisions-eligibility` and `runs retry-decisions` return
`unsupported_capability`. Use
`results publish-decisions --snapshot` for a verified results cut.
[Bound preparation contract](data-contracts.md#grouped-decisions-bound-preparation-v1)

<a id="grouped-decisions-rubric-preparation"></a>

## Decisions rubric preparation

For a RunSpec V4 `openai/decisions` rubric, use
`execution.request_grouping.mode: auto` to group eligible questions. For
independent scoring, configure one question per physical request explicitly:

```yaml
execution:
  mode: live
  request_grouping:
    mode: single
```

`bulk_live` accepts the same grouping setting. Use `run --config FILE` or
prepare and start in separate invocations. Bound independent scoring requires
the explicit `single` setting in the configuration file.

```console
judgmentllm runs prepare --config FILE --run RUN --store STORE --json
judgmentllm runs start --run RUN --store STORE --json
```

Preparation seals the requested `live` or `bulk_live` mode, ordered questions
and rubric levels without accessing credentials. Start uses the ordinary
`OPENAI_API_KEY` credential and can incur charges. It reopens the original
store, sealed preparation and unchanged inputs under executor ownership.
`resume --run RUN --store STORE` can start or recover the same sealed run.
These commands preserve original attempts and receipts. An ambiguous send
stays unresolved unless the original operation can be reconciled. Untouched
eligible requests can proceed.

For automatic grouping in either mode, add
[`--progress-jsonl`](#decisions-live-progress) to `runs start --json` to
receive advisory progress on a POSIX stderr pipe.

Use `--preparation-seal SHA256` on start to check an expected seal. To prove
which preparation committed after a lost reply, save the identity from
`runs prepare-identity` and pass it to prepare and `runs preparation-proof`.
Omitting the option for OpenAI rubric preparation creates the identity in
the sealed manifest. The other supported preparation routes require the
caller-supplied preparation identity. Starts on `mock/synthetic` use the
exact supplied seal.

### Gemini Decisions bound rubric start and recovery

For RunSpec V4 `gemini/decisions` with model `gemini-decision-1` and
`task_kind: rubric`, the same offline preparation and proof commands support
explicit `auto` or `single` grouping in `live` and `bulk_live`. Save the
caller-issued preparation identity and verify the proof in the original store
before the first start. Use its exact `data.source_manifest_sha256`.

```console
judgmentllm runs start --run RUN --store STORE --preparation-seal SHA256 --json
```

Start checks the seal, the original store and unchanged sources and settings
before forwarding through the pinned Gemini Developer Decisions SDK. The seal
binds the declared credential source and any account scope. Each process uses
its configured Gemini Developer credential. Account continuity across
processes is unverified.

If the process exits before returning its reply, inspect `runs status` and
repeat the same sealed start. It can recover retained receipts and dispatch
eligible original attempts that never crossed the send boundary. Completed
attempts retain their original results and usage. A send without sufficient
local acknowledgment evidence stays unresolved and cannot be sent again.

Bound Gemini rubric runs require the sealed start command for recovery.
Plain `resume`, explicit subset retries, changed inputs or configuration,
frozen-snapshot execution and native Batch are unavailable for these runs.
Use ordinary status, export and provenance commands on the original run.
Use the [verified result handoff](#grouped-decisions-result-handoff) to save
and reopen a settled Gemini rubric cut from that bound run.
The existing bound start progress stream applies to grouped OpenAI rubric runs.
[Public execution and qualification](public-execution.md) ·
[Bound preparation contract](data-contracts.md#grouped-decisions-bound-preparation-v1)

### Gemini Decisions bound comparative start and recovery

Use RunSpec V4 with `task_kind: pairwise`, `gemini/decisions`, model
`gemini-decision-1` and explicit `pair_presentations`. Use
`execution.request_grouping.mode: single` explicitly for independent
questions in `execution.mode: live` or `bulk_live`. Use
`execution.request_grouping.mode: auto` for grouped questions in `live`.
Save the caller-issued identity from `runs prepare-identity` before passing it
to `runs prepare --preparation-identity ID`. Verify the committed preparation
with `runs preparation-proof` using that same identity. Match the ordered
schedule from `results provenance --include-occurrences` to the proof seal
before the first `runs start --preparation-seal SHA256`.

Use the original run ID, store and proof seal for every start. Start checks
the original store, configuration, sources and ordered request commitments
before resolving the configured Gemini Developer credential. If a start
reply is lost, inspect `runs status` and repeat the same sealed start. It
recovers retained receipts and sends only eligible untouched work from the
original schedule. Successful and uncertain attempts keep their original
identities. Ambiguous sends remain unresolved. Explicit retries require
verified account continuity, which this route cannot establish. Use
`results publish-decisions` in the original store and save the reported V2
handoff digest to reopen the selected comparative result cut. The cut
includes pending and uncertain members in provenance and canonical rows
for the outcomes available at publication.
[Preparation and proof](data-contracts.md#grouped-decisions-bound-preparation-v1)

### TypeSafe Jev bound rubric start and recovery

For RunSpec V4 `typesafe/systemone` with `model: jev-1.14.0` and
`task_kind: rubric`, the same prepare, proof and sealed start commands support
automatic and explicit single-question grouping in `live` and `bulk_live`.
Save the caller-issued preparation identity before prepare. Pass the original
run ID, store and proof's `data.source_manifest_sha256` to `runs start
--preparation-seal SHA256` for execution and recovery. Proof and status are
local queries. Start verifies the sealed store and unchanged originals before
the TypeSafe SDK forwards using the process's `TYPESAFE_API_KEY` on the
sealed System One route.

Account continuity across processes is unverified. Recovery can use committed
receipts and dispatch untouched eligible requests. A send without sufficient
complete-response or definitive rejection evidence stays unresolved. Explicit
subset retry is unavailable on these bound rubric runs. Use the same sealed
start after an interrupted execution. [TypeSafe route contract](typesafe-decisions.md)

### TypeSafe Jev bound comparative start and recovery

Use RunSpec V4 with `task_kind: pairwise`, `typesafe/systemone`, model
`jev-1.14.0`, and explicit `pair_presentations`. For grouped requests use
`execution.mode: live` with `execution.request_grouping.mode: auto` and
`max_questions_per_request`. For independent requests explicitly set
`execution.request_grouping.mode: single` and choose `live` or managed
`bulk_live`. Bound grouped `bulk_live` is rejected before run reservation.
Save the caller-issued
preparation identity before prepare. Verify the committed seal using
`runs preparation-proof` and match the V5 occurrence schedule from
`results provenance --include-occurrences` to that seal.

Start and recover with the original run ID, store and
`runs start --preparation-seal SHA256`. Start verifies the original preparation
and sends through the existing System One adapter using `TYPESAFE_API_KEY`.
Recovery projects retained receipts and can dispatch untouched original work.
Uncertain sends stay unresolved. Explicit subset retry requires account
continuity evidence that this route lacks. [TypeSafe route contract](typesafe-decisions.md)

<a id="grouped-decisions-result-handoff"></a>

### Decisions result handoff

```console
judgmentllm results publish-decisions --run RUN --store STORE --json
judgmentllm results open-decisions --run RUN --store STORE --handoff-sha256 SHA256 --json
```

Pass the string run ID and original store from the scoring handle. Publication
is an explicit offline export. For a sealed V4 comparative Decisions run with
explicit pair presentations, it publishes the current V5 occurrence and
provenance bundle together with canonical JSONL at that bundle's result
high-water mark. It supports zero-result, partial and complete cuts. The full
sealed occurrence schedule is present in each cut. Save the returned digest
alongside the original run ID, store and executable manifest seal. It selects
the same cut even after the run advances.

Bound Jev Choice supports in-store publication and, for grouped runs, separate
publication of a settled original cut, including terminal invalid results and
definitive rejections. A prepared, in-flight or unresolved run cannot publish
that handoff, even when all result rows are already durable. Its V2 handoff binds
V5 provenance with question rows V1, Jev physical rows V3, and the ordered
occurrence schedule. Grouped questions share their original physical attempt
and its usage row. Reopen uses the original store and saved handoff digest.
[Comparative receipt](data-contracts.md#comparative-decisions-result-handoff-v2)

For a separate publication of an automatically grouped V4 comparative cut,
choose a new directory outside the original execution store.

```console
judgmentllm results publish-decisions --run RUN --store STORE --destination CUT --source-quiescent --json
judgmentllm results open-decisions --run RUN --store STORE --destination CUT --handoff-sha256 SHA256 --json
```

For separate publication, `--source-quiescent` confirms that the selected run
and its retained artifacts are stable. Keep source paths and mount topology
stable through the command. Stop external edits, moves, and cleanup of the
selected run's files, including through other accounts and filesystem aliases.
The publisher takes the existing run lock without modifying it. If the run is
busy, wait for its executor or publisher to finish and retry. Unrelated runs
may continue using the same local SQLite registry.

The publisher opens SQLite read-only in one transaction. Normal SQLite WAL/SHM
coordination is allowed, including when committed changes are still in WAL.
The local filesystem must allow SQLite to access or create those sidecars as
needed. Publication creates no source execution or result records. Regular-file and
artifact identity checks still apply. Detected changes to the selected run's
artifact names prevent publication. Reads can advance access timestamps.
If a committed forwarding receipt would be absent from the in-store V5 cut,
separate publication refuses before staging. Check the run locally with
`runs status` and retry publication once normal run recovery reconciles
the submission.

Create the destination under an existing caller-owned parent with no group or
other write access. Ancestors must be controlled by the caller or root, with
sticky directories allowed where permissions protect the selected entry.
Keep the source and destination paths stable through publication, including
against moves by trusted owners. Publication rejects symlinks, overlapping paths
and existing destinations. Use a local Linux filesystem that supports directory sync
and atomic no-replace rename.

Keep the reported digest with the original run, seal, store and destination.
If rename succeeds and final durability cannot be confirmed, the error supplies
the digest. If the reply is lost, hash `CUT/handoff.json` in the trusted
destination reserved exclusively for that attempt and verify that selection
with `open-decisions`. This verifies the bytes present at that path. A missing cut after
interruption can be published again to an absent path. Reopen requires the
explicit digest and uses only verified files. Omit the destination for an explicit
in-store publication or to reopen a cut previously published there.

Rubric publication accepts settled OpenAI Decisions V4 rubric runs in
`live` or `bulk_live`. It accepts automatic grouping and explicit single
grouping sealed by `runs prepare` in the original store. It requires a
normalized result for every original question and one physical row per original request.
Unsuccessful results, including invalid ordered answers, are retained. A run
with unresolved sends or missing original results is ineligible.

Gemini Developer Decisions V4 rubric publication requires a bound V11 run
prepared with automatic grouping or explicit single grouping in `live` or
`bulk_live`. Every original question must have its terminal result from
a resolved response or a definitive transport rejection bound to the
original invocation. Attributable invalid results remain in the cut.
Both commands use the original store and require no
credentials. Gemini binds V4 provenance, including the provider's physical
usage and evidence, and canonical results at their selected high-water marks.

Jev rubric publication requires a bound V10 run with all original attempts
settled. Version 4 of the handoff binds canonical results and version 3 of
Decisions provenance, which contains question rows V1 and Jev physical rows
V3. Each original named result and its physical usage keep their original
identities, including invalid grouped members and definitive rejections.

Rubric publication uses the existing Decisions provenance and canonical JSONL
exporters. It checks the physical and question rows against the sealed original
transport commitments within the provenance read snapshot. It selects the result
high-water mark from that cut and verifies the question links to the normalized
results and physical usage before issuing a handoff. If publication stops before
issuing a handoff, any completed ordinary exports remain available. An explicit
repeat can issue a fresh pin for the same cut. Publication does not change the
run's execution records.

On success, save `data.handoff_sha256` alongside the run handle. Both commands
return a version-1 control envelope with the run ID, null `run_status`,
`data.handoff_version` (1 for OpenAI rubric V2, 2 for comparative V5,
3 for Gemini rubric V4, 4 for Jev rubric V3), and the single
`artifacts.handoff` file path. Reopen uses the saved digest and original store,
verifies the referenced files locally, and works on a read-only store without
opening SQLite or publishing anything. A verification error returns no artifact
paths. The handoff commands are available on Linux with procfs and
store/registry file creation identity, including ext4.
[Rubric receipt and limits](data-contracts.md#grouped-decisions-result-handoff-v1) ·
[Comparative receipt](data-contracts.md#comparative-decisions-result-handoff-v2) ·
[Gemini rubric receipt](data-contracts.md#gemini-decisions-rubric-result-handoff-v3) ·
[Jev rubric receipt](data-contracts.md#typesafe-jev-rubric-result-handoff-v4)

## Managed storage estimates and failures

Where available, preparation, planning, exact prepared-request preview and
local status include `data.storage_estimate` with
`storage_estimate_version: 1`. The `scope` is `run` or `selection`.
`location` identifies the local destination. `physical_requests`,
`pending_requests` and `logical_tasks` are counts. All byte fields are
integers. `prepared_input_bytes` and `available_bytes` are null when
unavailable. `estimated_retained_growth_bytes` and
`estimated_peak_additional_bytes` estimate additional use from the reported
point in the workflow. `forecast_shortage` is null when available space
is unavailable.

Use the same optional `--store` on `plan` and `templates preview --prepared`
that you intend to use when preparing or running the study. The estimate
follows the execution precedence of explicit store, `JUDGMENTLLM_RUN_HOME`,
then configuration `output_path` (default `run-data` beside the configuration).
`runs preview` measures the original sealed run store. A config-only preview
cannot anticipate a later store override or the destination of a separate
export or backup. Planning and preview do not write to the estimated store.

A forecast shortage emits a `storage_forecast_shortage` diagnostic during a
supported preparation, plan or preview. It keeps the normal exit code and a
single stdout JSON envelope. Local status exposes the current fields on
request. Collection does not repeatedly warn about the forecast.
Completed managed Batch status estimates the remaining audit publication
when the catalog has no named audit for the current result cut, even when
there are zero pending requests.
Estimates describe the selected volume and workload and are subject to
actual response shapes, concurrency, reader lifetimes and filesystem
behavior. Inspect actual managed catalog, WAL and free-space figures with
`runs storage --store <original-store> --json`.

An observed exhaustion may report `data.storage_failure` with `phase`,
`location`, `available_bytes`, `required_bytes`,
`accepted_remote_jobs`, `accepted_remote_jobs_truncated` and `recovery`.
Unavailable byte counts and unverified job lists are null. Check the same
saved run after freeing space. The narrow scoring receipt retains its
existing schema and delivers the storage diagnostic on stderr. Batch status
can report `data.result_expirations`. The `provider_file_metadata` basis is
the observed schedule for a verified OpenAI or Gemini result file.
`documented_anthropic_retention` is a policy-derived estimate of 29 days from
the accepted job's creation time. Anthropic's job `expires_at` is its
processing deadline. Each date is advisory and availability still depends
on retrieving the result. Missing metadata leaves expiration unknown.
[Anthropic Batch retention](https://platform.claude.com/docs/en/build-with-claude/batch-processing#batch-storage-and-privacy)

A managed Decisions publication failure after sealing its cut includes
`storage_failure.cut_id` and the affected volume. Repeat publication with
that `--cut-id` against the original store after making space or choosing a
new destination. Verified objects already present at the destination can be
reused.

## Offline prepared-request preview

```console
judgmentllm templates preview --config FILE --item-id 001 --trait 02 --json
judgmentllm templates preview --config FILE --item-id 001 --trait 02 --prepared --json
judgmentllm templates preview --config FILE --pair-uid PRESENTED_UID --prepared --json
```

The first command returns the rendered display. For supported Decisions,
OpenAI Responses Batch and Gemini Developer Batch routes, `--prepared` returns the
[versioned artifact view](data-contracts.md#prepared-request-preview-v1)
through the existing JSON control envelope. Decisions reads committed initial
artifacts from a temporary local preparation. Both Batch previews compile the
initial requests and reproduce their commitments in memory. These previews
operate offline without credential lookup.

For Decisions, each exact request includes `prompt_text`, the retained display
for that physical partition. It combines the shared input and ordered question
instructions. For the exact provider request, use `payload_text`, which
preserves those values as separate fields along with the native questions,
choices or scale labels, and applicable provider settings. Decisions uses
shared input and question fields in place of chat messages and roles. The
rendered command alone shows the first matching partition's display.

For rubric scoring, select an item. A trait selects its whole physical request.
Omit the trait to inspect all initial partitions for that item in preparation
order. For comparison, select the exact presented `pair_uid`. A V4 Decisions
occurrence can include other criterion members in the same partition. A source
or unscheduled pair ID does not resolve to a presentation. A missing selection
returns `not_found` and an unsupported route returns `unsupported_capability`,
both with exit 2.

Prepared Decisions inspection has a cumulative 16 MiB budget for the report
phase, including selected prompt and body reads and a conservative estimate of
JSON output. The command checks this budget after local preparation and before
reading the selected artifacts for the report. An over-budget selection returns
`validation` with exit 2. Use `--trait` to select a single partition. If that
partition exceeds the budget, use a smaller request group or input. OpenAI
Decisions also returns exit 2 with the incompatible setting for local rejections
of `strict_capabilities`, `execution.tier`, or score levels outside the
supported range.

The OpenAI Responses and Anthropic Messages Batch previews cover RunSpec V3
native rubric and independent forced-choice requests on the exact Luna, Terra,
Haiku 5.5, and Sonnet 5.5 routes. Use `--item-id` and optional `--trait` for
rubric scoring or `--pair-uid` for a scheduled comparison. Use the provider's
native JSON Schema mechanism, no requested tier, and a built-in or simple
template. The installed SDK and local preparation guards apply. Requests
preserve the validated grouping, exemplars, output order and generation
settings. OpenAI cache-off uses explicit-only mode with zero breakpoints.

With explicit caching on these routes, the request's optional `cache`
metadata describes protected markers, cohort commitments, matching request
counts, estimates and warnings across the bounded preview. These are offline
preparation details. See [cache configuration and privacy](prompt-caching.md#exact-prepared-preview-and-privacy).

Prepared inspection bounds the root document at 16 MiB and bounds YAML
expansion. The OpenAI and Anthropic Batch previews limit the
combined configuration, reference, template and input files to 1 MiB, and the
full local plan to 64 physical requests and 768 logical rubric tasks. They
also require
`prompt.limits.max_output_bytes` of at most 16 MiB and a conservative
1 MiB pre-serialization bound for each neutral rubric schema. Preparation
checks the rubric plan and schema limits before rendering. A 16 MiB cumulative budget for prompts, bodies
and framed rows bounds rendering and encoding as the remaining allowance
shrinks. The direct OpenAI cache-off view hashes the framing and body without
assembling a row and budgets for selected-body compilation before encoding.
The other views use their native compiler and checks the resulting row
size against the artifact budget. Both enforce a 16 MiB report budget. The
source and preparation limits apply to the whole run even when selecting one trait.
Over-budget inputs return `validation` with exit 2. Use a smaller review
configuration or source file for whole-run limits and `--trait` to narrow a
report selection.

The Gemini Developer Batch prepared view supports RunSpec V3
`models.generate_content` native rubric scoring and forced-choice comparisons on
`gemini-3.5-flash-lite` and `gemini-3.8-flash`. Use `--item-id` for rubric scoring or the exact scheduled
`--pair-uid`, including the distinct UID for a reversed occurrence. The same
local compiler as `batch prepare` supplies the GenerateContent body, prompt,
native output schema and keyed JSONL row commitment. Comparisons include the
original and presented item order and the positional essay aliases. The
[offline preparation settings](native-batch.md#native-comparative-preparation)
apply, including omission of unset settings and rejection of unsupported
controls. The view establishes offline preparation bytes only. Submission and
serving qualification are outside its scope.

Gemini prepared preview also limits combined source files to 1 MiB, limits
`prompt.limits.max_output_bytes` to 16 MiB and compiles at most 64 physical
requests. The full plan shares a 16 MiB prompt, body and row budget, with a
conservative rendering allowance for JSON escaping. The selected output has
a separate 16 MiB report budget. Both capture modes screen the bounded plan for
private content. Other Gemini Batch configurations can use the rendered view,
which reports `gemini_batch_preview_version: 1`, `availability` and `text`.
Rendered `exact` refers to the local Batch prompt. Prepared inspection of
non-native output is rejected before opening referenced files.

For a Batch preview, the request and attempt IDs and row commitment identify
the bounded inspection plan with run ID `preview`. The exact prompt and body
do not depend on how the eventual run is partitioned. Review the sealed
preparation for actual shard IDs and per-job capacity, especially when job
size or queue limits differ from the preview plan.

## Prepared Batch occurrence crosswalk

```console
judgmentllm batch crosswalk --run RUN --store STORE --json
```

The command reads sealed pairwise Batch preparations locally, including minimal
capture before submission. On success, the version-1 CLI envelope puts the
run ID in `run_id` and the versioned [crosswalk fields](data-contracts.md#prepared-batch-occurrence-crosswalk)
in `data`. A saved retry attempt appears there once its member is committed.
The command accepts a run ID or a run directory, just like local Batch status.

For a bounded control response, publish the same rows to a JSONL file.

```console
judgmentllm batch crosswalk --run RUN --store STORE --file --json
judgmentllm batch crosswalk --run RUN --store STORE --file --bundle-id BUNDLE_ID --json
```

`artifacts.crosswalk` gives the local file path. `data` gives the [versioned
file descriptor](data-contracts.md#file-backed-batch-occurrence-crosswalk)
with the original run seal and exact byte identity. Use `--bundle-id` with
`--file` to read the membership of an existing `results provenance` Batch audit.
The Python equivalent is `export_batch_crosswalk(RUN, store=STORE,
bundle_id=BUNDLE_ID)`, with the bundle ID optional.

Add `--destination DIRECTORY` to `--file` to use an existing researcher-owned
directory outside the execution store. The same descriptor and immutable
object layout apply there. This works for preparation crosswalks and named
audit cuts.

## Verify an original rubric Batch schedule

```bash
judgmentllm batch rubric-schedule --run RUN --store STORE \
  --source-manifest-sha256 PREPARATION_SHA256 --bundle-id BUNDLE_ID \
  --audit-manifest-sha256 AUDIT_SHA256 --destination DIRECTORY --json
```

Use the exact original preparation seal and the ID and digest of an already
published audit. This command supports ordinary direct OpenAI Responses
rubric Batch (audit V2) and ordinary Anthropic Messages rubric Batch for
Haiku and Sonnet (audit V3). It also supports an accepted, one-job configured
Gemini Developer native JSON Schema rubric run sealed as V16, V18 or V19
for Gemini 3.5 Flash-Lite or Gemini 3.8 Flash (audit V4).

The cut must contain verified original acceptance and may have zero results.
For ordinary OpenAI and Anthropic waves, pass the saved ID and digest of the
named original audit. Add `--include-retries` for a named cumulative audit
with appended retry jobs. The command rejects a mismatch between the flag
and the selected audit. Both cuts export the complete sealed original
schedule, including assessments with no admitted results. Anthropic waves
use the verified V3 publication cut, including an expanded wave seal that
fits in one job. For each accepted wave job, verification reopens the
committed create binding that preceded acknowledgment at the cut. The
historical Anthropic single-job route uses its original create receipt and
committed binding. Gemini verification binds the original named create receipt,
configured route, input File and physical members to the chosen audit.
Use `--create-receipt-sha256` if you also saved the Gemini create receipt digest.
Add `--require-settled` to require settlement at the named cut. Single-job
OpenAI and Anthropic use their saved settled registrations. OpenAI waves
use terminal statuses, collector-owned EOF or authoritative source absence,
and complete member accounting for the jobs at that cut. Anthropic waves
require a collector-owned EOF and complete physical member receipts for each
job in the selected scope. The reader verifies owned EOF and the available
prefix evidence even when a missing or withheld member leaves the cut partial.
Gemini requires an exhausted source and a receipt for every original physical
member. Settled cuts can contain unsuccessful assessments.

Use an existing destination directory separate from the execution store.
The command verifies the original store read-only, then writes the
content-addressed [schedule JSONL](data-contracts.md#verified-original-rubric-batch-schedule)
in that directory. Verification scratch stays outside the execution store.
The source run directory must resolve to its canonical path inside the store.
The reader rejects source directory aliases before creating verification scratch.
Historical Gemini verification uses the sealed preparation and registered
evidence in the original store. It can reopen an earlier cut after collection
has advanced or the original config and inputs have been removed.
The Python entry point is `export_batch_rubric_schedule`.

## Export original Batch terminal outcomes

```console
judgmentllm batch terminal-outcomes --run RUN --store STORE \
  --source-manifest-sha256 PREPARATION_SHA256 --bundle-id BUNDLE_ID \
  --audit-manifest-sha256 AUDIT_SHA256 --destination DIRECTORY --json
```

Use the original preparation seal and the exact bundle ID and manifest digest
of a published V2 OpenAI Responses, V3 Anthropic Messages, or V5 Gemini
Developer audit. Supply an existing destination directory separate from the
execution store. The command verifies the named cut in one read-only registry
snapshot and streams the diagnostics into a bounded JSONL object. It publishes
the content-addressed file after verification completes. The result envelope
identifies the output at `artifacts.terminal_outcomes`. The Python entry point
is `export_batch_terminal_outcomes`.

See the [terminal outcome contract](data-contracts.md#original-batch-terminal-outcomes-v1)
for the descriptor, limits and row fields.

## Verify a comparative Batch result cut

```console
judgmentllm batch result-cut --run RUN --store STORE --bundle-id BUNDLE_ID --reader-sha256 PAYLOAD_SHA256 --json
```

Use the bundle ID of an already published comparative Batch audit. A saved
preparation or acceptance reference supplies the original run and seal.
Save the successful result-cut response separately to identify the collected
snapshot. A partial cut stays partial when the run later settles.

Query `installed-identity --json` on the same executable and use the reviewed
`package_payload_sha256` as the reader pin. On reopening a saved cut, also pass
its `data.crosswalk.audit.manifest_sha256` as `--audit-manifest-sha256`.
The [result-cut envelope](data-contracts.md#verified-comparative-batch-result-cut)
contains file descriptors. It reads the existing crosswalk from the run
directory, or from an explicit `--crosswalk-store DIRECTORY`.

If the crosswalk is absent, explicitly export it into a separate existing
directory and then point the reader there.

```console
judgmentllm batch crosswalk --run RUN --store STORE --bundle-id BUNDLE_ID --file --destination DIRECTORY --json
judgmentllm batch result-cut --run RUN --store STORE --bundle-id BUNDLE_ID --reader-sha256 PAYLOAD_SHA256 --crosswalk-store DIRECTORY --json
```

## Managed bulk-live

### Managed V3 generative live retry

Prepare a supported Responses, Messages, or Gemini Developer GenerateContent live
or bulk-live configuration in a managed store using `runs prepare`. A new
preparation permits explicit retry on verified eligible requests. Add
`--automatic-retry` at preparation to permit the approved pacing classes on
advancing calls. Check `data.generative_run.managed_live_retry` and retain the
preparation seal. Saved original-only references retain their original policy.

```console
judgmentllm runs prepare --config RUN.json --run RUN --store STORE --json
judgmentllm runs start --run RUN --store STORE --json
judgmentllm runs live-retry --run RUN --store STORE --inspect --page-size 100 --json
judgmentllm runs live-retry --run RUN --store STORE --selection-file SELECTORS.jsonl --json
judgmentllm runs live-retry --run RUN --store STORE --action resume --json
judgmentllm runs live-retry --run RUN --store STORE --action outcome --json
judgmentllm results provenance --run RUN --store STORE --view original --json
judgmentllm results provenance --run RUN --store STORE --view cumulative --json
```

Use the returned `data.cursor` as `--cursor` to continue with the same
selector, if any. `data.counts` covers all matching requests in the run.
`data.requests` contains just the current page of physical groups. A selector
file has one JSON object per line with `item_id` and `trait` for rubric
assessments or `pair_uid` for comparison occurrences. Small rubric selections
can repeat `--assessment ITEM TRAIT`. The paired `--item-id` and `--trait`
flags also work when supplied in matching order. For comparative runs, repeat
`--pair-uid ID`. Use one selector form per command.
Include all members of every selected physical request. Omitting the selector
chooses all verified eligible groups. Repeating a selection refers to its
saved operation and can advance it if still active. After it settles, use
`--action new` for a disjoint selection. Inspection and outcome retrieval are
local. Outcome defaults to the latest saved operation. To read an earlier one,
pass its reported `data.operation.operation_id` as `--operation-id ID` with
`--action outcome`. An advancement uses the original
credential and permits at most one additional physical send per original.
Uncertain submissions stay held. An authoritative pacing delay persists across
processes. If `--deadline-seconds` expires while waiting, use `--action outcome`
or resume the same saved operation later. Run `runs cancel --run RUN --store
STORE --json` while the run is idle to stop original and retry scheduling.
The stop persists across subsequent starts and resumes. It preserves the
uncertainty of already-forwarded work.

Before the first nonempty retry registration, the original view shows the
current original results. Registration freezes that cut. The cumulative view
opens a cut of the evidence available at publication, including subsequent
original or retry results. Each cut links physical attempts, scientific results
and provider-reported usage.

### Original V3 generative runs

For a supported Responses, Messages, or Gemini Developer GenerateContent
route, set `execution.original_only = true` in a V3 live or bulk-live
configuration with cache off. Select an original local V3 store explicitly.
Use `runs prepare --config FILE --run RUN --store STORE --json` without
credentials. Retain `data.generative_run` and the original sources. For
full capture, inspect a committed `--item-id` or `--pair-uid` with
`runs preview --run RUN --store STORE --expected-seal SHA256 --json`.

Use `runs start --run RUN --store STORE --preparation-seal SHA256 --json`
with the configured credential, or `runs resume --expected-seal SHA256`
with the same run and store. Only untouched original requests are eligible.
Optionally limit new admissions in the invocation with `--max-new-requests`.
This stops new scheduling and lets admitted work settle. A lost or uncertain
submission remains visible for reconciliation. Keep the original directory
and registry. Copies do not inherit execution authority.

Bulk progress reports the actual in-flight physical send count and running
peak observed at the SDK boundary. `--progress-jsonl` sends advisory frames
to a draining standard-error stream. The final invocation reply also
includes `peak_physical_concurrency`. Credential-free status reports the
untouched original count. Reopen the same scientific and physical cut using
`results provenance` and its linked canonical result export.

`judgmentllm run --config FILE` selects `live` or `bulk_live` from the
configuration. Bulk-live uses the same scoring requests and route-specific
controls as live. `execution.bulk_limits.requests_per_minute` is an optional
positive integer per run. Production routes reject `tokens_per_minute` during
offline validation because they lack a verified complete token bound.

`resume` uses the original mode and limits. An unresolved attempt needs
independent reconciliation evidence before retry. `runs cancel --run RUN`
stops local scheduling for an idle run under its ownership lock. For an
active foreground run, interrupt its executing process.

`results provenance --run RUN` publishes immutable physical-attempt records
for bulk-live, including attempts without results. Generative runs publish
`physical.jsonl` and `physical.csv` with ordered member/result links. Decisions
retain their question and physical companions. A reservation appears only
when the snapshot includes both the debit and its registered receipt. CSV
companion cells contain JSON. Reservations are local scheduling evidence,
separate from reported usage and cost.

For sealed V3 original-only rubric runs, live and bulk-live provenance
also includes [`assessments.jsonl`](data-contracts.md#original-live-rubric-assessment-schedule).
Read its full original response-and-trait schedule even when the cut has
no normalized results. The linked physical companion records the attempts
as of the same cut.

For sealed V3 comparative runs with an initial transport commitment, the same
command includes [`occurrences.jsonl`](data-contracts.md#comparative-live-occurrence-crosswalk)
in the provenance bundle. This also enables provenance for ordinary live runs
with those commitments. Use the bundle's `result_high_water_mark` with
`results export --run RUN --high-water-mark N --format jsonl` to read the
matching normalized results. The bundle retains the physical attempt and
occurrence evidence even when the result export is empty.

For V4 Decisions runs with explicit sealed pair presentations, add
`--include-occurrences` to publish the
[original grouped schedule](data-contracts.md#grouped-decisions-occurrence-crosswalk)
in the same bundle as question and physical evidence. The option requires
verified original membership, including for saved runs with no results.

`results provenance --run RUN --store STORE --bundle-id BUNDLE_ID --json`
reopens a named native Batch audit through the original run store.
[OpenAI V2 verification](native-batch.md#verify-a-saved-openai-batch-audit)

## PR C production Decisions addition

[Native OpenAI Decisions](openai-decisions.md) now uses the ordinary V4 installed
Python/CLI lifecycle with official SDK 3.42.1 and offline synthetic acceptance.
Production acceptance, privacy-filtered replay and physical provenance have
additive versions; historical synthetic contracts remain exact. Normalized/R
schema 1, SQLite3 and the existing R assertions remain unchanged. Live
qualification, Jev/Gemini integration and release remain deferred.


## PR B: native preparation and provenance

The same `validate`, `plan`, `templates preview`, `run`, `resume`, status/listing
and result-export services now dispatch explicit RunSpec V4 for `mock/synthetic`.
The V4 plan is independently versioned and has no legacy trait-groups field.
Verified V4 status/summary/validation reports carry typed `decisions` detail;
historical outputs omit that field, including nested listings. CLI envelope 1
and normalized result schema 1 retain their exact serializers and nulls.

V4 config files may set plain-text `prompt.output_instructions`. Omission/null
uses the task default; a nonblank string replaces it verbatim in preview and
preparation. This adds no CLI flag and grants no tie/explanation authority. New
question renderer 2 and historical renderer 1 are sealed independently; see the
[exact defaults and compatibility rules](decisions-lifecycle.md).

`judgmentllm results provenance --run RUN_ID --store STORE --json` invokes
`export_decisions_provenance`, publishing the narrow question/physical JSONL+CSV
bundle and returning its immutable manifest reference. This is separate from
`results export`, which retains all existing canonical/R contracts. See
[configuration, counts, null/zero and exports](decisions-lifecycle.md).
Production native routes remain unavailable until their C–E adapters.


Executable name: `judgmentllm` (distribution and import name planned as `judgmentllm`). CLI must call the same library functions as the Python interface, never parallel implementations.

## Implemented global commands

- `judgmentllm --help` displays the available global options and exits successfully.
- `judgmentllm --version` prints `judgmentllm VERSION` and exits successfully; the current development candidate is `0.1.0a3`.
- `judgmentllm` without arguments displays help and exits successfully.

These operations require no credentials and make no provider requests.

## Implemented Milestone 1 template commands

- `judgmentllm templates list` lists the three installed presets.
- `judgmentllm templates init --preset rubric_scores_only --output prompt.txt` copies a preset and refuses overwrites.
- `judgmentllm templates preview --config examples/run.yaml --item-id essay_001 --trait organization` previews the complete independent or grouped request containing that trait.
- `judgmentllm templates preview --config examples/pairwise.yaml --pair-uid comparison_001_reverse` previews one scheduled pair in its recorded presentation order.
- `judgmentllm templates preview --config examples/advanced.yaml --item-id essay_001` previews the one grouped advanced-template request.

Successful operations exit 0. Invalid arguments, configuration, files, selections, templates, or known capabilities exit 2. Preview prints prompt text to stdout and capability warnings to stderr; it does not require credentials or make requests. All commands reuse the documented Python functions. See [prompt guidance](prompt-guidance.md) for syntax and safeguards.

## Explicit v2 configuration

Existing `validate`, `plan`, `templates preview`, `run`, status, resume and export
commands accept explicit `schema_version: 2` configurations through the shared
Python services. Omitted version and explicit 1 remain v1; existing presets never
upgrade a configuration. V2 adds `prompt.output_order` (`together`,
`scores_first`, `explanations_first`) and `prompt.structured_output` (`auto`,
`text`, `native`). Separated layouts require rubric explanations; pairwise
permits only the default layout. Grouped requests still make one assessment call.

The current mock resolves auto to text with native unavailability recorded;
text explicitly selects textual schema instructions. Native fails preflight:
no provider-native translator or real model scoring is available. Requested
layout, exact generated contract/schema and resolved mechanism are reflected in
preview metadata and immutable request commitments. The CLI control envelope
and normalized exports remain schema version 1. Reserved reasoning, arbitrary
schema/JSON pass-through and incompatible controls are rejected.

`templates preview --json` returns one version-1 control envelope containing the
actual prompt and typed rendering metadata. Plain preview prints the same prompt
text. With explicit cache markers, omit item, trait and pair selectors. Both
preview formats give redacted marker diagnostics and fixed `pricing_guidance`.
JSON places the guidance in `data.pricing_guidance`. `validate` and `plan`
include optional marker diagnostics in `cache_advisory`.
[Explicit-cache diagnostics](prompt-caching.md)

Preview is an explicit local content display: it requires no credentials,
contacts no provider and creates no run/submission. See the installed-package
[synthetic v2 examples](../examples/v2/README.md) for preview, all layouts,
partial results/retries, winner-only pairwise, export and base-R import.

## Phase 4A evidence boundary

Phase 4A exposes standalone Python evidence records and offline extraction only.
It adds no CLI commands or control fields and does not persist evidence during
`run` or `resume`. Proposed `usage export` / `reasoning export` remain Phase 6;
reasoning settings remain rejected by current RunSpec validation. The existing
version-1 CLI envelope and assessment export formats remain unchanged.

## Implemented Milestone 2 lifecycle commands

The installed `judgmentllm` executable calls the same public services as Python.
Execution currently supports only `provider: mock`, `endpoint: synthetic`, and
`execution.mode: live`; it never substitutes the mock for another provider.
Validation and planning remain offline and can describe other configurations
with capability unknowns retained. Real adapters arrive in later milestones.

| Command | Options and behavior |
|---|---|
| `validate --config FILE` | Complete input/source validation; optional `--exhaustive-rendering` renders every actual request. |
| `plan --config FILE` | Exact logical task/request counts and grouping; token and price unknowns stay null. |
| `run --config FILE` | Blocking execution in this process; optional `--store`. |
| `resume --run RUN` | Blocking conservative recovery; optional `--store`, `--config`, `--use-frozen-snapshot`, and explicit retry controls below. |
| `runs list` | Bounded local listing; optional `--store`, `--limit` (default 100, range 1–1000), and opaque `--cursor`. |
| `runs status --run RUN` | Durable inspection without provider calls or original assessment sources; optional `--store`. |
| `results export --run RUN` | Immutable all-attempt export; optional `--store`, `--format jsonl\|csv`, `--view canonical\|r`, `--na-string` (default `NA`), and `--high-water-mark`. |

Each lifecycle command accepts `--json`. Template preview also supports the
version-1 JSON envelope; other template commands retain their text behavior. Lifecycle `--help --json` returns help text
inside a control response without executing the operation. All operations are
noninteractive; no authentication browser or confirmation prompt is started.

### Store discovery and durable identity

Store precedence is explicit `--store`, then `JUDGMENTLLM_RUN_HOME`, then the
available configuration's resolved `output_path`, then `./run-data`.
Run references accept the original run ID or an absolute run-directory path.
A conflicting explicit store and directory reference fails. Returned artifact
paths are absolute; run directories use the established hashed ID mapping and
must not be constructed by joining an original ID to `runs/`.

Keep runtime stores on a local filesystem outside cloud-synchronized directories.
A later process can inspect, resume, retry, or export using the same durable run.
Neither `run` nor `resume` claims that execution continues after its process exits.

`runs list` and `runs status` open existing registries read-only and validate their
schema without initializing or repairing them. Invalid existing registries fail;
missing stores retain empty-list/`not_found` behavior. Inspection creates no
JudgmentLLM artifacts or ownership records. SQLite-owned WAL/SHM coordination is
allowed so concurrent readers see committed, uncheckpointed work normally.

`resume --config` supplies the original compatible specification when needed;
it cannot replace the frozen configuration. Minimal Python-origin runs require
the original specification. Minimal capture always requires unchanged sources.
Full capture also requires unchanged originals by default;
`--use-frozen-snapshot` explicitly authorizes verified original snapshots for
that operation. Corrupt required snapshots still fail.

### Explicit subset retries

Retry controls belong on `resume`:

```bash
judgmentllm resume --run RUN_ID --store /local/store \
  --retry-task TASK_ID --retry-id retry-001 --json
```

Repeat `--retry-task` to select multiple tasks from **one original request**.
`--retry-id` is required with a selection. `--retry-id` and `--allow-completed`
are invalid without a selection. Selected previously completed tasks additionally
require `--allow-completed`. Obtain failed task IDs from an explicit result export.

The operation commits its exact membership and permission. Identical operation-ID
reuse resumes that original attempt; conflicting reuse fails. Successful siblings
are not included implicitly. Default bounded retry policy remains three physical
attempts per original request, including the initial attempt; persistent automatic
backoff applies only to eligible transient definitive nonacceptance. Earlier
unsuccessful attempts remain in audit exports after logical completion.

Unknown acceptance, unavailable accepted observations, invalid/refused completions,
and interruption alone never authorize automatic resubmission. Authoritative
nonacceptance discovered during recovery does not manufacture a prior normalized
outcome for explicit subset retry.

For OpenAI Decisions in live and managed bulk-live, both `resume` and `runs resume` reject an
explicit retry with exit 2, `error.category: retry_account_unverified`, and
`error.retryable: false`. This route has no enabled explicit retry workflow.
New originals record a private commitment to the credential used at the
forwarding boundary. Older sends may lack that proof, and declared
`account_scope` does not establish it. The commitment alone grants no retry
eligibility. The rejection
occurs before credential lookup and retry authorization. Plain resume can
recover saved observations. When an older prepared or claimed explicit retry
is the only pending work, plain resume returns the same disposition before
activating the run, preserving its durable status. In a mixed run, resume
leaves those attempts in their original state and processes independent first
sends and receipt recovery. A partial reply and subsequent status report the
count in `data.decisions.held_account_unverified_retries`. The physical
provenance retains each original attempt and submission ID with
`invocation_evidence: not_started`. Held retries have no bulk reservation.

### Mock execution inputs

`run` and `resume` accept these synthetic-service options:

- `--mock-ledger FILE`: original independent acceptance ledger; default
  `<store>/mock-service.sqlite3`.
- `--mock-fixture FILE`: strict version-1 JSON with `scenario` and optional
  `scenarios` keyed by original request UID, using documented `MockScenario` fields.
- `--mock-no-retrieval`: make authoritative observation retrieval unavailable.
- `--mock-no-reconciliation`: make authoritative submission reconciliation unavailable.

These controls are not `RunSpec` fields or arbitrary provider request JSON.
Custom ledger and fixture inputs must be supplied again after process restart.
Fixture text is not copied into runtime storage. Resume requires the original
ledger; replacement service identity and changed unfinished payload commitments
fail closed. A new authorized retry may use a changed synthetic outcome after
prior observations commit. A missing minimal-capture response is recovered only
from an established accepted observation with authoritative retrieval, never from
a deterministic recipe or matching hashes alone.

## Version-1 JSON control responses

JSON mode writes exactly one object followed by a newline to stdout, including
handled parsing and execution errors. Assessment rows go to explicit exports,
never to control stdout.

| Field | Contract |
|---|---|
| `schema_version` | Integer `1`, separate from assessment and persistence versions. |
| `command` | Canonical command, e.g. `run`, `runs status`, or `results export`; unresolved invalid commands use `unknown`. |
| `status` | Command outcome `ok`, `partial`, or `error`. |
| `run_id` | Original durable run ID, or null. |
| `run_status` | Durable `created/submitted/running/completed/partial/failed/cancelled`, or null. |
| `artifacts` | Absolute durable paths or explicit nulls; `{}` for commands without artifacts. |
| `data` | Small typed command-specific metadata, described below. |
| `error` | Null, or `{category, message, retryable}` with safe provider-neutral information. |

Artifact-bearing responses use `store`, `run_directory`, `registry`, `manifest`,
`results_jsonl`, `results_csv`, `results_r_csv`, and `export`. Result paths stay
null until an export has been published. `run` and `resume` do not implicitly
serialize the complete result history. No temporary staging path is returned.

Command `data` is the corresponding public model serialized with the top-level
run ID/state/artifacts removed:

- Validation: `valid`, input/source counts, bounded `issues`, `total_issues`,
  and `truncated`. Failed validation retains null unknown counts.
- Planning: `task_kind`, response/pair/source counts, exact `logical_tasks` and
  `requests`, `trait_groups`, scoped `capabilities`, cache policy/report,
  nullable token/cost estimates, and pricing applicability.
- Execution/resumption/status: configuration scope, capture, timestamps,
  planned/materialized/current logical task counts, request/attempt/result and
  unsuccessful historical counts, retry count, submission certainty,
  executor/recovery state, and nullable usage.
- Listing: bounded `runs` and `next_cursor`; each run is a typed status summary.
- Export: `export_id`, format/view, row count, `result_high_water_mark`,
  `incomplete_source`, and `files` containing absolute path, SHA-256, and byte length.

Successful validation example:

```json
{"schema_version":1,"command":"validate","status":"ok","run_id":null,"run_status":null,"artifacts":{},"data":{"valid":true,"response_count":2,"pair_count":0,"source_count":2,"issues":[],"total_issues":0,"truncated":false},"error":null}
```

Unknown-run example (exit 2):

```json
{"schema_version":1,"command":"runs status","status":"error","run_id":null,"run_status":null,"artifacts":{},"data":{},"error":{"category":"not_found","message":"durable run or resource was not found","retryable":false}}
```

Partial processing returns `status: partial`, `error.category: partial_completion`,
and retained durable state/counts. Missing evidence remains unresolved; it does
not become an invalid judgment or an invented result row. A successful retry can
return `ok` while historical unsuccessful-result counts remain positive.

### Original scoring receipt

Use `judgmentllm run --config FILE --store STORE --json --scoring-receipt` to
select the [closed scoring receipt v1](data-contracts.md#original-scoring-receipt-v1)
inside the version-1 control envelope. This view covers the original blocking
`run` invocation for `live` and `bulk_live`, including partial processing on
exit 3. Plain `--json` still returns the standard run summary. Use the store
selected for the invocation together with the returned `run_id` for subsequent
status or export. Status describes the store at the time of inspection.

Receipt mode keeps stderr quiet by default. The explicit
[`--progress-jsonl` opt-in](#decisions-live-progress) can add advisory frames
for grouped OpenAI Decisions rubric runs on a POSIX stderr pipe. Receipt mode
always suppresses ordinary lifecycle, warning and diagnostic records.
Command errors carry a fixed message, category and retryability on
stdout. A failure before a valid original summary is available has null state
and counts and retains the original generated run ID if observed. A malformed
summary produces exit 1 with category `internal`. Argument parsing and help
use the ordinary control response, before the scoring view is selected.

### Stderr JSONL and privacy

In JSON mode each ordinary diagnostic or lifecycle progress line on stderr is a separate JSON object
with integer `schema_version: 1`, `event` (`diagnostic` or `progress`), `category`,
safe `message`, and nullable `run_id`. Coarse progress categories are `started`,
`prepared`, and `finished`. Emitted library warnings are translated to bounded safe
`validation_warning` or `runtime_warning` diagnostics; warning-as-error filters
remain enforced. The stdout envelope and process exit report command failures.
An available stderr also receives a safe diagnostic. A closed or backpressured
stderr pipe can lose diagnostics. On POSIX, each stderr pipe write has an
atomic size limit including the newline. A diagnostic that exceeds it uses
`run_id: null` and is dropped if it still exceeds the limit. Empty stderr is
valid for quiet successful queries.

No prompt, explanation, fixture text, raw response, provider body, credential,
traceback, or arbitrary exception/input representation is printed. Human mode
shows the same safe outcome, counts, and paths as readable text.

### Exit codes and durable state

| Code | Meaning |
|---|---|
| `0` | Command succeeded; inspect `run_status` and counts separately. |
| `1` | Execution, integrity/storage, or internal failure. |
| `2` | Usage, validation, unsupported capability/implementation, unknown resource, or invalid retry authorization. |
| `3` | Processing retained current unsuccessful outcomes or unresolved/incomplete work. |
| `130` | Handled interruption after cleanup, with available durable identity and artifacts. |

Error categories are `usage`, `validation`, `unsupported_capability`, `not_found`,
`retry_account_unverified`, `execution`, `partial_completion`, `interrupted`,
and `internal`. Retryability
means an automatic retry is appropriate; manual selection remains explicit.

A successful query of a failed run is exit 0 with `status: ok` and
`run_status: failed`. Exporting an incomplete run can likewise succeed and reports
`incomplete_source: true`. Cancelled runs can recover earlier accepted observations
while remaining cancelled; resume does not restart their scheduling. Local task
cancellation is not evidence of confirmed provider cancellation.

Hard process termination cannot guarantee a control envelope or exit 130. Later
processes use durable state and authoritative recovery. Installed-CLI acceptance
captures stdout, stderr, and exit status independently, including on Windows.

For a practical partial-run/retry/export walkthrough, run
`python examples/mock_recovery.py --output /local/fresh-example`. Each operation
uses the installed console in a separate process. For interruption of a longer
local mock run, Ctrl+C requests cleanup; preserve its returned run ID/store, query
`runs status`, then `resume` with the original configuration and mock inputs.
After hard termination, find the durable run with `runs list`; an inactive
`running` record requires recovery. Never infer that it is still executing.
Unresolved work may export zero rows; inspect `incomplete_source` and submission
certainty rather than manufacturing a score. Exit 3 indicates retained partial
work; historical failures remain after an authorized retry succeeds.

## Milestone 3 authentication and future commands

The authoritative [assessment output design](assessment-output-design.md)
defines these additions. Phase 3 implements offline authentication status.
Live verification and other proposed provider commands remain unimplemented.
Existing commands and version-1 control envelopes retain their meanings.

### Offline authentication status (Phase 3, implemented)

```bash
judgmentllm auth status
judgmentllm auth status --json
judgmentllm auth status \
  --require openai,anthropic \
  --json
judgmentllm auth status --require openai,anthropic --require gemini --json
```

The Python credential-status service and adapters share one resolver. Status
may inspect documented process-environment credential values transiently to
resolve presence, blank handling and precedence; it never prints, logs, persists
or returns those values. It opens no credential files and never constructs a
client that can contact a provider, refresh credentials or query metadata.
Statuses are `configured`, `missing`, `unknown`, `not_required`, `unsupported`.
Configured means a usable-looking source is present, without verifying validity.
Cloud identity state that cannot be established offline is `unknown`; Ollama
`not_required` describes ordinary local authentication, not daemon connectivity.

JSON reuses the version-1 control envelope. Command-specific data contains
`providers` (typed `CredentialStatus` records in stable registry order),
`required_providers` (unique provider IDs in the same registry order) and `requirements_met` (boolean). A record contains
`provider`, `auth_type`, `source`, `status` and nullable `diagnostic_code`;
identifiers and codes are nonsensitive allowlisted values, never arbitrary SDK
messages, usernames, account IDs, credential paths or secrets. Sources are
logical names such as `OPENAI_API_KEY` or `google_adc`. Missing or malformed
API keys have a null source. The human table may show expected variable names.
Rows always follow `openai`, `anthropic`, `gemini`, `vertex`, `together`, `ollama`,
`typesafe`, including when requirements select only a subset. Missing or unknown
optional credentials do not fail an ordinary query. See the [Python API](python-api.md#credential-diagnostics-phase-3-implemented)
for source precedence, blank/control-character policy and fixed diagnostic codes.

```json
{"schema_version":1,"command":"auth status","status":"ok","run_id":null,"run_status":null,"artifacts":{},"data":{"providers":[{"provider":"openai","auth_type":"api_key","source":"OPENAI_API_KEY","status":"configured","diagnostic_code":null},{"provider":"vertex","auth_type":"application_default_credentials","source":"google_adc","status":"unknown","diagnostic_code":"offline_identity_unknown"}],"required_providers":[],"requirements_met":true},"error":null}
```

Ordinary status exits 0 even if optional sources are missing, unknown or
unsupported. A required provider satisfies the check only with `configured` or
`not_required`. An unmet requirement returns the same typed data with
`requirements_met: false`, envelope `status: error`, `error.category: validation`
and exit 2. Unknown provider IDs and malformed/empty `--require` members are
usage/validation errors (exit 2); surrounding whitespace is not normalized. Repeated `--require` comma lists are unioned
and deduplicated; they do not change registry ordering. Do not add a new process
exit code. Status
creates no run, store or authentication artifacts and emits no credential
values, substrings or fingerprints. Handled interruption exits 130. JSON help
uses the existing version-1 envelope with `data.help`. Neither status command
tests authentication success, model access, SDK availability or daemon health.

### Explicit live authentication verification (proposed, not implemented)

```bash
judgmentllm auth verify --provider openai --json
```

This operation is opt-in and separate from status. Use only a documented suitable
non-generative check for the provider through the same execution resolver.
Do not claim that a check is free unless supported by provider documentation.
Use at most one suitable authenticated read, with no automatic pagination or
retries; do not hide this operation inside smoke preflight. If a model-generation
request would be required, return unsupported and direct
the user to explicitly authorized `providers smoke`. No implicit billable probe,
browser login, token refresh during offline status, or model fallback is allowed.

`data` is the typed `AuthVerification` record: requested provider, public source
identifier, operation identifier, UTC date, `verification_status` and nullable
safe `diagnostic_code`. Verification statuses are `authentication_accepted`,
`credentials_rejected`, `permission_denied`, `network_unavailable`, `rate_limited`,
`unsupported`, `inconclusive`, and `not_required`. Ollama may return `not_required`
with a separate connectivity state; daemon connectivity is not authentication
evidence. These states do not infer model access, service tiers, batch permissions
or structured-output support.

| Verification outcome | Envelope status / error category | Exit |
|---|---|---|
| Authentication accepted or not required | `ok` / null | 0 |
| Rejected credentials, permission denied, network/service unavailable, rate limited | `error` / `execution` | 1 |
| Known provider without suitable check | `error` / `unsupported_capability` | 2 |
| Unknown provider or invalid arguments | `error` / `validation` or `usage` | 2 |
| Inconclusive evidence | `partial` / `partial_completion` | 3 |

Only safe classification is displayed; no raw SDK error or response body enters
stdout/stderr. Rate/network inconclusiveness must not be labelled invalid
credentials. A successful check is authentication evidence, not qualification.

### Authorized provider smoke tests

```bash
judgmentllm providers smoke --provider openai --endpoint responses \
  --model MODEL_ID --allow-billable --max-requests 2 \
  --max-output-tokens 256 --json
```

Provider, endpoint and model are required; no default model substitution.
The command must require `--allow-billable` before any potentially billable
model request. Even local endpoints require deliberate command invocation;
remote requests never arise from status, preview or ordinary CI.
`--max-requests` defaults to 2 and permits 1–4; the complete minimum qualification
requires both rubric and forced-choice probes, so a smaller allowed probe run
cannot qualify that full feature set. `--max-output-tokens` defaults to 256 and
is a positive cap that must be supported and enforced by the chosen endpoint;
unsupported enforcement fails before submission. Initial qualification disables
automatic retries and stops when the request allowance is exhausted. Caps bound
requests/output, not a hard monetary cost. Document model-specific reasoning
budget semantics and unknown prices before an authorized run.

Optional `--reasoning-capture summary|provider_text` requires provider support,
full capture and explicit retention authorization through that option; it does
not request hidden internal reasoning. Capture/effort options obey the same
RunSpec validation as normal execution. Live fixtures use synthetic student
responses only. Qualification records include exact scope, SDK version/date,
features, outcomes, reported usage, reliable cost when available and limitations.
Credential presence, successful status/verify, or an SDK install cannot advance
`live_qualified`. JSON returns the existing envelope with bounded summary data
and durable nonsecret qualification/evidence paths; output assessment rows go
to files, never to control stdout. Standard exit categories/codes apply.

### Companion evidence exports and run controls

The following companion export commands describe the proposed interface.
The current installed CLI uses `results export` for scientific rows.
For verified per-attempt usage on supported saved generative and Batch
runs, use the [installed R readers](study-handoff/public-r-execution.md).

```bash
judgmentllm usage export --run RUN --store /local/store \
  --format csv --view r --na-string NA --json
judgmentllm reasoning export --run RUN --store /local/store \
  --format jsonl --view canonical --json
```

Both commands accept `--run` (required), `--store`, `--format jsonl|csv`
(default `jsonl`), `--view canonical|r` (default `canonical`), `--na-string`
(default `NA`), `--high-water-mark` and `--evidence-high-water-mark`.
`r` is valid only with CSV; `--na-string` applies only to that R-compatible view.
Canonical CSV retains the established `\N` null/escaping rules and nested JSON
cells; the R view uses the selected marker and rejects literal collisions.

`--high-water-mark` selects the existing result revision boundary;
`--evidence-high-water-mark` selects the new append-only evidence revision
boundary. Both are nonnegative integers. If omitted, capture both current
boundaries in one database snapshot; a supplied result boundary without an
evidence boundary uses that same transaction's current evidence boundary.
Reject unknown future cuts or combinations whose evidence excludes links needed
by selected assessment results. Return both actual cuts in a new typed
`EvidenceManifest`, separate from the unchanged assessment `ResultManifest`.
Repeated matching cuts/options converge to the same immutable export.

Usage export publishes request/observation facts plus revision audit and a
result-to-evidence bridge, including failed/no-result submissions and retries.
Reasoning export publishes only authorized retained records/references; unavailable
or redacted evidence retains availability metadata and null text/paths. Both use
bounded streaming and atomic publication, existing store discovery and safe
artifact reports. Neither contacts a provider or invents missing evidence.
Control stdout contains bounded metadata and file paths, never reasoning text.
The [Python API design](python-api.md#proposed-evidence-export-services) specifies
the corresponding shared service signatures.

Usage exports include a `ProviderObservationMetadata` version-1 companion,
with one row per observation even when usage counts are null. Return its durable
path/hash/length as nullable `EvidenceManifest.observation_file` using the existing
`ExportFile` model; absent legacy metadata stays unavailable. Canonical JSONL/CSV
and R-compatible audit views retain `requested_order` (the rubric layout enum,
null for pairwise), nullable root `observed_key_order`, `member_key_orders`
(`{array, index, trait_id|null, keys|null}`), `order_adherence`
(`adherent|mismatch|unknown`), `order_evidence`
(`raw_output_text|raw_tokens|reassembled_stream|unavailable`), and nullable safe
`unknown_reason`. CSV encodes root/member key lists as JSON cells and preserves
unknowns using its documented missing marker. Minimal capture retains only
safely observable nonsensitive metadata under the authoritative retention policy;
only allowlisted contract keys and known trait IDs enter public metadata. An
unsafe key makes its affected sequence null and adherence unknown with
`unknown_reason: unsafe_key_names`; an unknown trait ID becomes null, with stable
indices and content-free counts. No original order evidence means unknown, never
reconstructed order. Join through the existing identity bridge, without adding fields to every grouped trait row.
Control stdout contains only bounded export metadata. An order mismatch remains
diagnostic, without invalidating scores or enabling retry.

Output layout is configured through implemented schema-version-2
`prompt.output_order: together|scores_first|explanations_first` (`together`
default), independent of `execution.grouping`. Each group makes one call.
Scores-only runs reject a nondefault explanation layout. Implemented
`prompt.structured_output: auto|native|text` defaults to `auto`; selected native
schema presentation is frozen with the request; provider-native transport remains
later work. Future reasoning controls belong under typed `generation.reasoning`, separate from
assessment explanations and `capture: full|minimal`. Credentials never belong
in RunSpec. Version-1 configurations and historical normalized result schema 1
remain readable without rewriting their identities or artifacts.

## Future commands and integrations

The offline `batch prepare/submit/status/collect/resume/cancel` namespace is
implemented through the shared [native-batch services](native-batch.md), including
V3 OpenAI Responses and Chat Completions with separate offline Batch evidence.
Plain `batch status --run ID --store STORE --json` reports the verified original
preparation seal in `data.source_manifest_sha256` for a sealed Batch run.
The seal and status come from one local read in the version-1 envelope.
A failed `batch prepare` reports the attempted run ID when available, null
`run_status`, and empty `artifacts`. Storage exhaustion can also report
`data.storage_failure`. Use local Batch status to inspect any retained preparation.
Other provider batch integrations, actual caching controls and model catalogs
retain their separately assigned workstreams.
The functional CLI-first `rubricLLM` wrapper arrives in Milestone 6; ordinary R
workflows need no resident Python process or HTTP server. Optional local-loopback
FastAPI and `serve` arrive in Milestone 7. No future command is implemented as
an alias for mock execution.

JSON control and diagnostic records escape non-ASCII characters, preserving exact decoded IDs and paths even through locale-limited redirected Windows streams.

### Phase 4B evidence compatibility

CLI control envelope 1 and existing assessment exports remain unchanged. New
stores internally commit safe provider evidence separately from result rows;
ordinary status/JSON/diagnostics never include provider reasoning text. Existing
nullable result token columns stay unchanged. No `usage export` or `reasoning
export` command is added before Phase 6. Historical schema-1 stores are inspected
and exported without migration or fabricated evidence.

## OpenAI Phase 5A non-generative diagnostics

`auth verify --provider openai [--json]` now performs exactly one protected
OpenAI models-list read through the shared credential resolver. It never generates
an assessment, paginates, retries or qualifies a model. Its typed
`AuthVerification` includes provider, logical source, operation, UTC `checked_at`,
`verification_status` and a fixed nullable diagnostic code. Existing version-1
control envelopes and the verification exit-code table above apply.

`providers models --provider openai [--model EXACT_MODEL_ID] [--json]` returns a
bounded model-list snapshot with `models`, requested-model visibility, completion
state and actual SDK-call count. `not_visible` means absent from a complete list;
a failed or incomplete read leaves missing-model visibility unknown. Account and
owner fields are excluded. Successful authentication/listing does not establish
endpoint, parameter, native schema or assessment support. Other providers remain
unsupported by these commands in Phase 5A. Offline `auth status` is unchanged.

The earlier general `providers smoke` command remains deferred. Phase 5A uses a
separate reproducible qualification harness requiring explicit source, endpoint,
model, mechanism, synthetic data, consent, evidence location and shared request,
token and spending limits. It never runs from ordinary CI or implicitly after CI.


Phase 5A assessment-output diagnostics are available through the separate
read-only Python inspection service documented in `python-api.md`; this adds no
CLI command or control-envelope field. Ordinary status and result exports never
display protected unvalidated assessment text. The qualification harness reports
safe diagnostic metadata, keeps historical plan reports readable, and requires a
fresh source-bound version-2 plan for new execution. Positively terminal invalid
assessments can advance within that fixed matrix; uncertainty cannot.


The repository qualification report adds `case_status` to distinguish pending,
unresolved, rejected, accepted without usable observation, completed valid or
invalid assessment, refusal, truncation, and local evidence-integrity failure.
`matrix_execution_complete`, `all_assessments_valid`, `valid_assessment_count`, and
`invalid_assessment_count` distinguish completing the planned matrix from passing
its assessment checks; independent live qualification review remains required.


## Phase 5B Anthropic Messages

Existing validate/plan/preview/run/resume/status/export commands dispatch explicit
RunSpecV3 Anthropic Messages configurations through the additive production
protocol. Control JSON and normalized exports keep their versions. For auto/native policies, required
`prompt.native_mechanism` is `anthropic.messages.output_config.format`; text/native/
auto admission is documented in the [Messages guide](anthropic.md).
`auth verify --provider anthropic` and `providers models --provider anthropic`
are separately invoked network reads; `auth status` remains offline. Development
and qualification-plan preparation never run either read against Anthropic.


## Phase 5C Gemini Developer

The existing validate/plan/templates-preview and run/status/resume/cancel/export
commands accept explicit RunSpecV3 Gemini Developer configurations at endpoint
`models.generate_content`. No new execution command or control-envelope version
is added. Offline commands never resolve credentials or construct SDK clients.
Explicit `auth verify --provider gemini` and `providers models --provider gemini`
perform one bounded non-generative read without pagination; authentication
acceptance is separate from model qualification. See the [Gemini guide](gemini.md)
for native authority, key precedence, capture, usage and conservative recovery.
The repository qualification script exposes plan/report only, with no live executor.


## Vertex Phase 5D1

Existing validate/plan/preview/run/resume/export syntax supports explicit V3
`provider: vertex` / `endpoint: models.generate_content`. See the [Vertex guide](vertex.md)
for required nonsecret project/location and explicit ADC/separate-key selection.
`auth status` stays offline; Vertex key/invalid-mode records have additive
`status_version:2`, while historical default ADC status and control envelope1
are unchanged. `auth verify --provider vertex` and `providers models --provider
vertex` return unsupported (exit2), with zero SDK calls. Batch/bulk, live
qualification execution and capability promotion remain deferred.

Phase5D2a extends only repository script `scripts/qualify_vertex.py`, with
`candidate-plan --source-commit SHA --auth-mode api_key|adc --evidence-dir DIR`
and `verify|report --evidence-dir DIR --plan-sha256 EXPECTED_SHA256`. Candidate
planning requires explicit nonsecret `GOOGLE_CLOUD_PROJECT`; global/model/API/SDK
scope is fixed and credential values are never read. The original `plan` command
still creates the unchanged deferred version-1 proposal. New version-2 seals are
private/external, immutable and independently scoped per mode, with zero authorized
calls. No execute command, installed lifecycle change or CLI-envelope revision
is added. See the [construction and verification guide](vertex-live-qualification-proposal.md).


## Vertex qualification script (Phase 5D2b)

Repository-only `scripts/qualify_vertex.py execute` adds explicit one-shot
qualification; installed CLI commands/envelope1 remain unchanged. Required options
are `--evidence-dir`, `--authorize-plan-sha256`, `--authorize-source-commit`,
`--auth-mode api_key|adc`, `--location`, `--reviewed-request-count`,
`--reviewed-reserved-estimated-usd`, `--reviewed-estimated-ceiling-usd`,
`--accept-billable-calls` and `--accept-full-synthetic-capture`.
`GOOGLE_CLOUD_PROJECT` must explicitly match the private plan. The script prints
safe report JSON on completion and fixed diagnostics on failure. This command can
make billable calls only during separately approved future execution.

`verify --evidence-dir DIR --plan-sha256 EXPECTED_SHA256` preserves the original
offline verifier. `report` now provides read-only execution inspection with the
same required independent digest. Both work without credentials or SDK clients.
The [executor guide](vertex-qualification-executor.md) documents the immutable
sidecar, uncertainty/recovery rules, report digests and post-merge reconstruction.
No live calls are authorized by implementation or CI.


## Issue #39 PR2-B repository study workflow

From the clean source checkout, `python -m judgmentllm.study` exposes
`verify-originals`, `configure`, `verify`, `eligibility`, `preview`, `schema`,
`preflight`, `plan` and `proposal` offline. Preview/schema/preflight select an
exact model, scenario and tier; `--trait` also selects holistic CJ and
`--reverse` explicitly selects its separate presentation audit. Plans preserve
exact SDK body, prompt, schema and projection commitments without submission.

The separate `execute` and `recover` operations require independently supplied
proposal digest, authorization record, private account/price proofs and shared
external campaign state. A proposal is never consent. `status`/`report` recheck
retained evidence without credentials; `export` uses existing immutable
JSONL/CSV/R exports. `cancel` records an idle/interrupted campaign stop; active
cancellation uses the existing engine's Ctrl-C cleanup. Installed lifecycle CLI
names and envelope version 1 are unchanged. See the
[beginner guide](../examples/study-native/README.md) for complete commands,
immutable limits and current blockers. These commands qualify neither a model
nor an account. PR2-C adds the offline `controls` matrix and separately selectable
`reasoning_comparison` / `temperature_acceptance` proposals. The original 50/30
library remains unchanged. Extension execution additionally requires explicit
98-request/USD16/68,400-second cumulative consent; original suites retain their
independent 66-request/USD10 sub-cap. No proposal authorizes a provider call.

`execute --max-new-cases N` accepts integers 1–98, counting new physical HTTP
handoffs at the existing durable reservation guard. Omission retains sequential
execution. The limit returns normally without changing proposals, consent,
campaign identity, journal schema, allocations or start times. Terminal cases and
recovery bookkeeping do not count; uncertainty never authorizes replacement.
`recover` rejects this option. Reports add `suite_execution_state` and safe
assessment/physical identity metadata. Execution additionally returns invocation
`max_new_cases`, `new_handoffs` and `case_limit_reached`; this transient reason is
not persisted as a campaign event. Existing holds, cancellations and integrity
checks retain precedence. Resumption rechecks the original budget and deadlines
before any new credential lookup or handoff. An incomplete pause reports
`awaiting_explicit_execution`, never completion.

`check-admission --proposal DIR --proposal-sha256 DIGEST --authorization FILE
--proofs DIR [--campaign DIR]` verifies source, sealed requests, explicit consent,
proof hashes and existing report state without credentials, a provider client,
generation or starting a suite clock. Credential matching remains deferred until
authorized execution. No consent is created by this operation.

The checkout-only Linux launcher `python -m judgmentllm.keyring --provider NAME
[--provider NAME] -- judgmentllm ARGS...` loads only selected GNOME keys into the existing
resolver's environment. It replaces itself with the ordinary CLI; status and
signals belong to that process. It accepts JudgmentLLM arguments, not arbitrary
shell commands. `-- study execute|recover ARGS...` instead forwards the selected
provider names to the repository study CLI's `--keyring-provider` options. The
study executor resolves only its current case's credential, after source, consent,
proof, checkpoint and budget admission. Read-only study commands never look up
keys. Vertex selection uses `api_key` explicitly; `--vertex-auth-mode adc` retains
ADC and reads no key. The helper and study module are excluded from wheel and
sdist, and the public distribution retains only the existing `judgmentllm` console.
See the [operator guide](../examples/study-native/live-qualification.md).


## M5 PR3 OpenAI Batch dispatch

Use the existing `batch prepare/submit/status/collect/resume/cancel` commands with a V3 generative OpenAI config. Omit all mock flags; explicitly supplied mock defaults are also rejected. `status` without refresh remains local and `poll` does not collect. Current collection failures use processing exit 1, bounded pending work exit 3 and local inspection keeps a successful envelope with durable failure details. [Contract](native-batch.md#openai-generative-batch-m5-pr3).

For an already submitted run, `batch collect --wait --poll-interval-seconds 1
--deadline-seconds 30` waits for verified accepted jobs and collects at most one
present source. The wait interval must be positive. Polling stops at the first
new terminal job or source discovery, with up to 30 rounds. Use `--max-polls`
to set a lower positive limit. Pending work returns exit 3 and can be collected
again from the same store. Durable integrity or collection failures return exit
1. [Wait and collection contract](native-batch.md#wait-for-accepted-jobs).

### Extended native Batch collection

```console
judgmentllm batch collect --run ID --store STORE --wait --wait-seconds 86400 --json
```

`--wait-seconds` sets the overall wait, including preflight, collection and
time between passes. It requires `batch collect --wait` and accepts positive
values up to 86,400 seconds. Omitting it keeps the existing short wait.
`--deadline-seconds` sets an explicit pass limit. Extended wait accepts
explicit pass limits up to 30 seconds. The default is 30 seconds. With the
default, a current ordinary OpenAI Responses original output file with a
saved prefix can use up to 90 seconds in one collect-only pass within the
overall wait. Waits with `--advance-waves` retain the 60-second replay ceiling.
[OpenAI source replay](native-batch.md#ordinary-openai-responses-original-waves)
The native wait ceiling of 30 polling rounds per pass stays in effect. Extended wait uses at most one round
and collects at most one present source per pass. A round can poll multiple
jobs in the initial verified scope. When that scope still has actionable
work, the waiter releases ownership and idles for 30 seconds or the longer
requested `--poll-interval-seconds`. A nearer overall deadline or approval
expiry ends the idle wait early.

The standard JSON envelope and exit codes apply. Exit 0 means collection
settled. Exit 3 means pending or incomplete evidence, including a reached
deadline, an interrupted provider read, or a pass whose limits could not admit
the next read. Durable integrity and collection failures return exit 1. A
study approval already expired at admission returns exit 2. Ctrl-C returns
exit 130 after owned read cleanup. A fresh invocation can use the existing
receipts and durable collection evidence while the original approval permits it.
[Accepted-job contract and route limits](native-batch.md#extended-collection-wait)

### Run and collect original OpenAI Responses waves

```console
judgmentllm batch collect --run ID --store STORE --wait --advance-waves --json
```

Use this command on a sealed ordinary Responses wave run to start or continue
its original jobs. It authorizes uploads and creates for as-yet-unsent jobs.
Those are ordinary billable Batch requests. The command defaults to a
24-hour invocation bound. Set `--wait-seconds` for a shorter
wait. The provider's completion window starts separately for each accepted job.
With only `--wait`, the existing accepted-job collection behavior applies.

The command checkpoints verified results and usage before moving on. It
releases the run lock between passes and uses the existing poll interval floor
when a provider job remains pending. Use the same command and store after exit 3
or interruption. The run keeps every original receipt. A missing member,
unverified result source or uncertain send holds the slot. The command sends
no replacement jobs automatically. For progress, add `--progress-jsonl`.

Prepare with full capture, native structured outputs, cache off and an explicit
output-token cap. Defaults are 5,000 physical requests or 32 MiB of exact
encoded input per job. Use `--max-job-requests` and `--max-job-input-bytes`
to set targets up to 25,000 and 134,217,728 bytes. Jobs may split sooner under
the saved model queue allowance. `--queue-input-tokens` supplies the known
allowance, and `--queue-utilization-percent` defaults to 80. Explicit job
controls also select the wave lifecycle for a one-job run.

Probe `judgmentllm --capabilities` for
`openai-responses-study-batch-capacity-v1`. New wave status includes
`data.openai_capacity` with requested and clipped sizes, quota source and
allowance, result limits and original job count. Original job entries contain
the physical member count, exact input bytes, estimated demand, the reason the
partition ended and the number of locally recorded member receipts. A receipt
count alone does not prove full source settlement. When `next_job_ordinal` is
present, run local `batch status --original-job-offset ORDINAL --json` for the
next page. Audit companions retain all original receipts at the cut.

For slower or larger sources, supply `--wait --wait-seconds SECONDS` to
collect-only, or add `--advance-waves` to authorize dispatch too. A short
`--deadline-seconds`, smaller `--max-result-rows` or constrained `--max-io-steps`
can report a partial result with a saved frontier. Omit the per-pass controls
to use admitted source sizing. Historical seals keep their original bounds.
[Wave admission and collection bounds](native-batch.md#ordinary-openai-responses-original-waves)

### Batch collection progress

Add `--progress-jsonl` to `batch collect --json` to receive advisory
`batch_progress` records on a stderr pipe. The option works for collect,
short wait and extended wait. Managed collection streams on Linux, macOS
and Windows. `batch prepare --json --progress-jsonl` uses
the same channel for [local preparation](#batch-preparation-progress).
Without the option, stderr keeps its existing format.
Ordinary diagnostics can appear on the same pipe with their existing
`diagnostic` event. Machine stdout still contains the single control envelope,
and the process exit and the envelope remain authoritative.

Each progress frame is one ASCII JSON object and LF, at most 512 bytes total.
Fields marked nullable use JSON null for unavailable values. Frames omit
the optional managed `collection` object until a checked snapshot is
available. Frames contain fixed keys and enums, with no identifiers, paths,
usage or costs. Associate the stream with the
original run through the invocation and its final envelope.

| Field | Version 1 contract |
|---|---|
| `schema_version` | Integer `1`. |
| `event` | Literal `batch_progress`. |
| `mode` | `prepare`, `collect`, `wait`, or `extended_wait`. |
| `stage` | Collection uses `started`, `pending`, `heartbeat`, `settled`, `partial`, `deadline_expired`, `approval_expired`, `interrupted`, and `failed`. Preparation uses `started`, `indexing_inputs`, `building_shards`, `prepared`, `interrupted`, and `failed`. |
| `elapsed_seconds` | Whole monotonic seconds since the service started, bounded to the signed 32-bit integer range. |
| `wait_seconds` | Requested overall extended wait in seconds, finite and in `(0, 86400]`, or null. |
| `local` | Null or an object with `prepared_jobs`, `accepted_jobs`, and `missing_members`. Each is a nullable nonnegative signed 32-bit integer. |
| `collection` | Optional managed snapshot. `phase` is `waiting`, `acquiring`, `processing`, `verifying`, `publishing` or `finished`. `expected`, `saved`, `new` and `failed` are physical-result counts. `saved` is the earlier durable count and `new` is the count durably admitted in this invocation. `jobs`, `accepted` and `ready` count prepared, accepted and observed terminal provider jobs. `source_bytes`, `source_total`, `rate` (results per second) and `eta_seconds` may be null. |

`local` comes from a status summary the service already obtained.
`prepared_jobs` counts durable shards and `accepted_jobs` counts locally
projected accepted submissions. `missing_members` counts local attempts with
no result row. These are run-wide counts and may include a job accepted by
another invocation. The iterator still operates within its original scoped
receipts. A zero missing count can coexist with pending source proof.

`started` precedes collection. Elapsed time, the overall wait deadline and the
first pass budget share the service-entry timestamp, before any observer runs.
Managed snapshots appear about every three seconds and at phase transitions.
Counts advance after checked durable commits. The estimated time remaining
uses the recent local collection rate. Earlier routes emit up to one
intermediate frame per ten seconds, independently of polls and waits. `pending` gives the first or
changed local snapshot from an extended pass that left actionable work.
`heartbeat` means the latest snapshot is unchanged or still unavailable. It
makes no claim about current provider state.
Ticks delayed by synchronous work are skipped. At most one terminal frame
follows, after collection and owned cleanup, before the control response.

`settled`, `partial` and `failed` reflect the collection outcome. A partial
extended wait at its overall deadline is `deadline_expired`. An observed study
approval expiry is `approval_expired`. Per-pass limits and interrupted provider
reads can still return `partial`. A handled caller interrupt is
`interrupted`. Early CLI validation before collection and hard termination can
leave the stream empty or without a terminal frame.

Pipe writes are best effort and can drop frames under backpressure. There is
no event backlog or flush wait. Capture stderr as a pipe for this feature.
Direct file or terminal redirection uses the existing diagnostics only. [R consumption](r-interoperability.md#streaming-batch-collection-progress)

### Batch preparation progress

`batch prepare --json --progress-jsonl` emits fixed phase transitions on
the same bounded, best-effort stderr pipe as collection. `mode` is
`prepare` and `wait_seconds` is always null.

| Stage | Meaning |
|---|---|
| `started` | Entered the offline preparation service before loading and checking the configuration. |
| `indexing_inputs` | Started indexing the assessment sources. Rendering checks follow indexing. |
| `building_shards` | Started forming the deterministic Batch shards. |
| `prepared` | The local manifest is sealed and the final local status was read successfully. Provider dispatch is a separate operation. |
| `failed`, `interrupted` | The service raised an error or handled a caller interrupt. Read the final control envelope and process exit for the outcome. |

`local` is null until `prepared`, when it carries the existing local status
counts. The control envelope keeps the existing `run_status` vocabulary.
For example, a newly sealed mock Batch can have `run_status: "submitted"`
and zero accepted jobs. Preparation emits at most four frames, with no timer or per-row
updates. CLI argument errors before service entry can leave the stream empty.
The channels for diagnostics and the final stdout envelope stay the same.

### Decisions live progress

Use `judgmentllm run --config FILE --store STORE --json --progress-jsonl`
for ordinary V4 OpenAI Decisions rubric execution in `live` mode or in
`bulk_live` with automatic request grouping. The option uses the same
[bounded POSIX stderr pipe](#batch-collection-progress)
as Batch progress. Ordinary diagnostic and coarse lifecycle records retain
their existing format. Other execution routes, Windows, and direct stderr
redirection emit no advisory frames.

Add `--scoring-receipt` to select the closed stdout receipt alongside the
same advisory frames. With both options, the frames require
`execution.request_grouping.mode: auto` in either `live` or `bulk_live`.
The stdout receipt and exit status remain authoritative for the outcome and
original run identity even if the stderr pipe closes or drops frames.

For an already prepared V4 OpenAI Decisions rubric with automatic request
grouping in `live` or `bulk_live`, use
`judgmentllm runs start --run RUN --store STORE --json --progress-jsonl`.
This streams the same advisory frames when starting or recovering the original
run. The usual diagnostics and version-1 stdout control envelope still apply.

Probe the same executable with `judgmentllm --capabilities`. This offline
command exits 0 and writes one JSON array of protocol identifiers to stdout.
The identifier `openai-decisions-grouped-rubric-scoring-receipt-progress-v1`
advertises the ordinary scoring receipt combination on POSIX.
`openai-decisions-grouped-rubric-bound-start-progress-v1` advertises the
bound start option on POSIX. This build returns an empty array on Windows.
Clients should require a successful JSON probe containing the exact identifier
for their command before opting in.

Every `live_progress` frame is an ASCII JSON object followed by LF, at most
512 bytes total. It has exactly six fields.

| Field | Version 1 contract |
|---|---|
| `schema_version` | Integer `1`. |
| `event` | Literal `live_progress`. |
| `mode` | Literal `live` for both supported execution modes. |
| `stage` | `preparing`, `executing`, `settled`, `partial`, `failed`, or `interrupted`. |
| `elapsed_seconds` | Whole monotonic seconds since `preparing`, bounded to the nonnegative signed 32-bit integer range. |
| `local` | Null or an object with `planned_tasks`, `planned_requests`, `completed_tasks`, `failed_tasks`, and `unresolved_submissions`. Each count is null when unavailable or outside the nonnegative signed 32-bit integer range. |

`preparing` marks entry to local source preparation for ordinary `run`.
For `runs start` it marks entry to reopening the original durable preparation
for execution or recovery. `executing` follows durable preparation. In `live`
mode it precedes the executor call and carries null `local`. In grouped `bulk_live`
it first marks executor entry before workers start, with logical task and
physical request totals from the sealed plan and null outcome counts.
Planned totals include work still awaiting dispatch.

Grouped bulk-live can repeat `executing` at the first durable response result
commit and at most once per ten seconds at later result commits. The executor
adds successful logical tasks from each newly committed result group to the
running `completed_tasks` count. If the executor finds prior durable send
reservations, `completed_tasks` is null. `failed_tasks` and
`unresolved_submissions` are null in these frames. Frame timing depends on
local result commits, so provider waits and rate limits can leave gaps.

`settled`, `partial`, and `failed` reflect the existing run outcome after
execution and adapter cleanup. When a run summary is available, `local`
copies its planned logical tasks, planned physical requests, completed and
failed logical tasks, and unresolved physical submissions. An exception after
preparation starts can emit `failed` with null counts. A handled keyboard
interrupt can emit `interrupted`.

In `live` mode either command emits at most three transitions. The reporter can
drop frames when the pipe is full or closed. Early validation
failures and hard termination can leave some or all frames absent. Use the
invocation and final envelope to recover the original run identity and store.
The advisory frames contain only the fields above.

### OpenAI Responses study admission

To use sealed study controls for a cache-OFF V13 native rubric run on an exact
study model, the store owner records one approval in an owner-only Linux store.
Prepare and inspect the run offline, then use the SHA-256 of its
`manifest.json`. Supply the
approved credential through `OPENAI_API_KEY` in the operator's environment.
`--credential-selector` names that source. It never takes a key value. The
owner must verify that the credential selects the intended project on its own.
Set `generation.max_output_tokens` and include any supported Responses
`generation.reasoning` effort or mode in the original RunSpec before preparing
the run. Omitting `reasoning.effort` and explicitly setting `medium` produce
different seals. Study approval requires omission of `temperature` and `top_p`.
[Reasoning controls](reasoning-controls.md#openai-responses-native-batch-preparation-114-132)

```bash
judgmentllm batch approve-openai-submit --run ID --store STORE \
  --manifest-sha256 SHA256 --credential-selector OPENAI_API_KEY \
  --expires-at EXPIRY_WITH_UTC_OFFSET --max-members N \
  --max-input-bytes N --max-output-tokens N --json
judgmentllm batch submit --run ID --store STORE --openai-study-seal SHA256 --json
judgmentllm batch status --run ID --store STORE --openai-study-seal SHA256 --refresh --json
judgmentllm batch collect --run ID --store STORE --openai-study-seal SHA256 --wait --json
```

Approval performs local verification and credential selection with zero provider
calls. Use the original sources and the same credential for sealed controls.
`--config` can supply the original config where required. Plain `batch status`
and export remain offline. `batch resume` with the seal can recover the original
job. Use `status --refresh` or `resume` first if a create receipt was retained
before it could be projected. `collect --wait` works with an already projected
job. An earlier upload alone cannot authorize a new create. Each new sealed
remote request requires current approval, including reads during collection.

The approval allows only the original study job. The explicit OpenAI Batch
retry command requires a verified ordinary sender.
Existing accepted receipts can still be recovered through the ordinary controls
or the original sealed controls where applicable. [Admission and account evidence](native-batch.md#openai-responses-study-approval)

#### OpenAI Responses local keyring handoff

On Linux, the same approval command accepts `--credential-selector provider=openai`
for one unlocked GNOME Secret Service item with that attribute. Use the
installed CLI with the OpenAI runtime and the existing locked Secret Service
runtime (Jeepney 0.9.0 and SecretStorage 3.5.0, also shipped by the
`gemini-batch-keyring` extra). Launch the installed console directly in the
approved desktop session with `OPENAI_API_KEY` absent. The selector is metadata
and can be passed as an argument. The key stays in the invoking runner's memory
and is passed directly to the SDK.

Use the same approval arguments above with `--credential-selector provider=openai`.
Use `--openai-keyring-seal SHA256` for the one explicit submit and for
`status --refresh`, `collect` (including `--wait`) or `resume`. The
`--openai-study-seal` flag selects the existing environment-bound path. Local
status and exports remain credential-free. The generic keyring launcher
rejects both OpenAI approval and sealed controls.

A fresh process in the original desktop session can project a retained create
receipt and read the original job. A different service, different item, or
locked or missing item ends the invocation locally. A consumed submit or
missing original create receipt also ends the invocation locally. Every provider
request, including a collection read, requires the exact approval to be current.
See the [scope and approval packet](native-batch.md#openai-responses-local-keyring-handoff).

### Ordinary OpenAI Responses direct rubric submit

Prepare one cache-OFF V13 rubric shard for exact `gpt-6-luna` or
`gpt-6.1-terra` on Responses. Use `structured_output: native` with
`openai.responses.text.format`, grouped or independent scoring, and an explicit
`generation.max_output_tokens`. Leave `temperature` and `top_p` omitted.
The original configuration may include supported reasoning, scored exemplars
and rubric explanation order. The explicit submit uses the configured
`OPENAI_API_KEY` and can run noninteractively.

```console
judgmentllm batch prepare --config CONFIG --run ID --store STORE --json
judgmentllm batch submit --run ID --store STORE --json
judgmentllm batch status --run ID --store STORE --json
judgmentllm batch collect --run ID --store STORE --wait --json
judgmentllm results provenance --run ID --store STORE --json
judgmentllm results provenance --run ID --store STORE --bundle-id BUNDLE_ID --json
```

The ordinary comparative submit limits also apply to this route. Save
`data.source_manifest_sha256` and `data.create_receipt` from the successful
submit. Repeating submit on the original store can recover a retained receipt
without credentials. If acceptance is uncertain and there is no verified
receipt, exit 3 leaves the original operation unresolved. Plain status stays
offline. Status refresh, collect and resume verify the original receipt
before using the original bearer for bounded reads. Keep the original store,
run and source configuration for continuation. A run with a committed study
approval uses the original sealed controls. See the
[ordinary rubric contract](native-batch.md#ordinary-direct-rubric-submission-and-recovery)
and [named V2 audit verification](native-batch.md#verify-a-saved-openai-batch-audit).

### Ordinary OpenAI Responses comparative submit

Prepare an independent forced-choice V3 comparative run with cache OFF and
strict native output on exact `gpt-6-luna` or `gpt-6.1-terra` Responses. With
`OPENAI_API_KEY` configured, explicitly submit the original one-shard run.
The command also works in noninteractive scripts and needs no separate approval.

```console
judgmentllm batch prepare --config CONFIG --run ID --store STORE --json
judgmentllm batch submit --run ID --store STORE --json
judgmentllm batch status --run ID --store STORE --json
judgmentllm batch status --run ID --store STORE --refresh --json
judgmentllm batch collect --run ID --store STORE --json
```

Supply any of `--max-members`, `--max-input-bytes` and `--max-output-tokens`
to check the prepared workload before the initial send. The output limit
requires a committed `generation.max_output_tokens` at or below that limit.
These checks measure workload. Any spend estimate depends on provider pricing
and billable usage. Python callers can pass `submit_limits=BatchSubmitLimitsV1(...)`
to `submit_batch()` or `asubmit_batch()`.

Save `data.create_receipt` and `data.source_manifest_sha256` from a successful
submit. The receipt's `remote_id` identifies the original provider job and its
`instance_id` joins the create intent in `operations.jsonl`. Repeating submit
can recover the same receipt from either an ordinary or a historical sealed
comparative run. An unresolved send returns exit 3 with `partial_completion`.
Status without refresh is credential-free. Refresh, collect and resume on an
ordinarily submitted job use the original credential and issue only provider reads.
[Receipt and recovery contract](native-batch.md#ordinary-comparative-submission-and-recovery)

### Ordinary OpenAI Responses multi-job execution

Use the same configuration as the ordinary rubric or native forced-choice
comparative route with full capture and an explicit output cap. Preparation
automatically seals multiple jobs when the exact input exceeds the local job
envelope. These commands operate on the original run and store.

```console
judgmentllm batch prepare --config CONFIG --run ID --store STORE --json
judgmentllm batch submit --run ID --store STORE --json
judgmentllm batch collect --run ID --store STORE --wait --json
judgmentllm batch resume --run ID --store STORE --json
judgmentllm batch collect --run ID --store STORE --wait --json
judgmentllm results provenance --run ID --store STORE --json
judgmentllm results provenance --run ID --store STORE --bundle-id BUNDLE_ID --json
```

Submit accepts one wave at a time with unknown account quota. After the active
job's result sources are exhausted and its original member outcomes are
retained, resume can dispatch the next sealed job using the original credential.
Repeat wait or collect when a job has additional result sources. Exit 3 on
remote controls reports pending work. Read `data.original_jobs` in seal order.
`capacity_waiting` means a later job is waiting for a wave claim.
`acceptance_uncertain` means an existing upload or create remains unresolved.
`upload_accepted` identifies an original input File with a retained upload receipt.
`ready` identifies an original job eligible for its first upload once the
invocation has authority. An `accepted` entry has `acceptance.create_receipt`
and its corresponding run, seal, shard and submission IDs. A receipt saved
before projection can appear there before it contributes to `accepted_jobs`.
Plain status and named audit reads require no credential. The optional submit
limits apply to the total original workload and the per-member output cap.

Save the original run, store and seal with each named audit ID for downstream
reads. The [route contract](native-batch.md#ordinary-openai-responses-original-jobs)
describes the envelopes, account binding, and recovery behavior.

### OpenAI Responses comparative admission

For new managed study runs, use the configured OpenAI key and ordinary
`batch submit` or eligible wave advancement. The archived commands below
apply to historical sealed V13 qualification. [Public execution routes](public-execution.md#execution-gates-by-route)

The V13 fixture uses the original #39 V3 comparative setup with independent forced choices,
cache OFF and strict native output on exact `gpt-6-luna` or `gpt-6.1-terra`
Responses. Prepare and inspect one shard offline. Set an explicit
`generation.max_output_tokens` and leave sampling omitted. Omit reasoning for
the study baseline. An explicit supported effort or mode binds that exact
condition to the seal, including explicit defaults.

Run the installed console in the approved Linux desktop session, with
`OPENAI_API_KEY` absent. The store owner records approval before submit,
identifying the exact run and seal and supplying both consent flags. The
flags acknowledge potential charges and provider retention for this single job,
including the requested 30-day expiry of Batch input and output Files.
Supply `--max-spend-microusd` as a positive integer in millionths of USD. Before
keyring access, the runner requires a matching versioned budget packet and
commitment from a trusted independent issuer. The runner checks the complete
shard's conservative token-based cost against both the owner and reviewer
ceilings. The existing byte limit bounds transport size. Sealed comparative
qualification approval and submit require a trusted issuer, which the installed
runner currently lacks. The command sequence below is exercised by the offline
installed fixture.

```console
judgmentllm batch approve-openai-submit --run ID --store STORE \
  --manifest-sha256 SHA256 --credential-selector provider=openai \
  --expires-at EXPIRY_WITH_UTC_OFFSET --max-members N --max-input-bytes N \
  --max-output-tokens N --max-spend-microusd N \
  --accept-charges --accept-provider-retention --json
judgmentllm batch submit --run ID --store STORE --openai-keyring-seal SHA256 --json
```

Approval performs zero provider calls. The first explicit submit requires the
original reviewed packet and can send one upload and one create. After the
sender is consumed, use receipt-backed reads. Previously accepted jobs keep
their original approval and receipt requirements.
A missing original receipt leaves acceptance unresolved and replay cannot send
a second upload or create. [Approval and retention contract](native-batch.md#openai-responses-comparative-admission)

### OpenAI Responses comparative collection

These keyring controls apply to historical sealed V13 originals.
For an already admitted original `gpt-6-luna` or `gpt-6.1-terra` V13 native
comparative job, use the existing installed keyring runner in the approved
Linux desktop session. Supply the original run ID, private store and manifest
SHA-256. Leave `OPENAI_API_KEY` absent. The runner verifies the original
approval, sender, upload and accepted-create receipts and uses the original
Secret Service item. A retained create receipt can be projected after a crash.

```console
judgmentllm batch status --run ID --store STORE --json
judgmentllm batch status --run ID --store STORE --openai-keyring-seal SHA256 --refresh --json
judgmentllm batch collect --run ID --store STORE --openai-keyring-seal SHA256 --json
judgmentllm batch collect --run ID --store STORE --openai-keyring-seal SHA256 --wait --wait-seconds 60 --poll-interval-seconds 30 --json
judgmentllm batch resume --run ID --store STORE --openai-keyring-seal SHA256 --json
judgmentllm results provenance --run ID --store STORE --json
judgmentllm batch crosswalk --run ID --store STORE --file --bundle-id BUNDLE_ID --json
```

Plain status and saved audit commands are offline. Successful and partial
collection return the version-1 JSON envelope with the original `run_id`,
`artifacts.store`, `data.source_manifest_sha256` and `data.batch`. Exit 0 means
collection settled and may include terminal invalid or errored assessments.
Exit 3 with `partial_completion` preserves the original job for a later
invocation. A scope or approval refusal returns exit 2, and
integrity or processing failures return exit 1. Preserve the original run
reference on partial completion or interruption. Comparative remote
cancellation and scientific retry remain disabled. [Comparative Batch contract](native-batch.md#receipt-backed-comparative-collection)

## Ordinary Haiku Messages Batch

Prepare one native-schema, cache-off rubric shard for `claude-haiku-5-5`.
Use grouped or independent scoring and an explicit `generation.max_output_tokens`
of at most 8,192 per request. Rubrics with explanations support `together`,
`scores_first` and `explanations_first`. Set `generation.reasoning.effort` to
`low`, `medium`, `high`, `xhigh` or `max` and `generation.reasoning.mode` to
`adaptive` as needed. Omit either field to leave that provider setting absent.
With a workspace-scoped
`ANTHROPIC_API_KEY` configured,
`batch submit --run ID --store STORE --json` or `submit_batch()` expresses the
user's execution intent. On acceptance, save `data.create_receipt` and
`data.source_manifest_sha256`. The receipt includes the original `remote_id`,
`instance_id`, `created_at` and `expires_at`. Repeating submit can recover it
locally. Lost acknowledgment returns exit 3 and leaves acceptance unresolved.

Plain `batch status` is offline. `batch status --refresh`, `batch collect`
(including `--wait`) and `batch resume` use the original configured key for
bounded reads of the original job. They can project an acceptance saved just
before interruption. Preserve the run and store on exit 3 and invoke collection
again to continue. Remote cancel, scientific retry, snapshot execution and the
OpenAI comparative submit-limit flags are unsupported on this route.
Save and verify the original create proof before binding a saved receipt to a
collection outcome. [Route and invocation limits](native-batch.md#ordinary-haiku-submission-and-collection) ·
[Original create proof](#original-anthropic-batch-create-proof)

## Ordinary Sonnet Messages Batch

Prepare one native-schema, cache-off direct rubric shard on `claude-sonnet-5-5`.
Use independent or grouped scoring, an explicit `generation.max_output_tokens`
of at most 8,192, and the supported reasoning and rubric explanation settings.
The ordinary Haiku command sequence and JSON envelope also apply here. Keep the
original run and store together. After an interrupted submit, repeating submit
can reproduce a committed `data.create_receipt` locally. Collection and resume
can also recover the original receipt before reading the pinned job. Without a
committed receipt, lost acknowledgment stays unresolved and exit 3 reports
partial completion. `batch collect --wait --progress-jsonl --json` writes
progress to stderr and the single outcome envelope to stdout.
[Route and invocation limits](native-batch.md#ordinary-sonnet-submission-and-collection)

## Ordinary Anthropic comparative Messages Batch

Use a V3 native comparative configuration for `claude-haiku-5-5` or
`claude-sonnet-5-5` with the
[original criteria and bounded settings](native-batch.md#ordinary-comparative-submission-and-collection).
Keep the original config, inputs and store. Configure the workspace-scoped
`ANTHROPIC_API_KEY` in the process environment.

```console
judgmentllm batch prepare --config FILE --run ID --store STORE --json
judgmentllm batch submit --run ID --store STORE --json
judgmentllm batch status --run ID --store STORE --refresh --json
judgmentllm batch collect --run ID --store STORE --json
judgmentllm batch resume --run ID --store STORE --json
```

Save `data.create_receipt` and `data.source_manifest_sha256` from submit.
If the submit reply is lost, use
[`batch create-proof`](#original-anthropic-batch-create-proof) with the run ID,
store and `data.source_manifest_sha256` saved at preparation. An accepted proof
contains the original receipt in `data.acceptance.create_receipt`. Use the original job for any
subsequent collection. Remote reads require the original credential. Plain
status and preparation crosswalks are offline.

Use `results provenance` to publish a named audit, then export its crosswalk
with `batch crosswalk --file --bundle-id BUNDLE_ID`. Open that immutable cut
using the installed [result-cut verifier](#verify-a-comparative-batch-result-cut).
The audit companions contain the original occurrences and attempts, observed
winners, and per-member usage. A partial cut retains its original watermark.

## Run and collect original Anthropic Messages waves

Check `judgmentllm --capabilities` for
`anthropic-messages-study-capacity-v1`. New ordinary native Messages runs
split at 5,000 physical requests or 32 MiB of encoded input by default.
Pass `--max-job-requests 25000 --max-job-input-bytes 134217728` to use the
expanded limits. Use a smaller count target if your workspace has a lower
queue limit. Keep the same run and store across all commands.

```console
judgmentllm batch prepare --config CONFIG --run ID --store STORE --json
judgmentllm batch submit --run ID --store STORE --json
judgmentllm batch collect --run ID --store STORE --wait --json
judgmentllm batch resume --run ID --store STORE --json
judgmentllm batch collect --run ID --store STORE --wait --advance-waves --json
judgmentllm batch create-proof --run ID --store STORE --manifest-sha256 SEAL --shard-id SHARD --json
judgmentllm results provenance --run ID --store STORE --json
```

Plain collection and status refresh read accepted jobs. Resume can collect
and advance one original job, and `--advance-waves` opts in to repeated
advancement within `--wait-seconds`. An exit of 3 retains pending or
unresolved work. Read the sealed job order in `data.original_jobs`.
For study runs, pass `data.anthropic_capacity.next_job_ordinal` to
`batch status --original-job-offset` until the cursor is null. Each page
reports aggregate counts. `--wait-seconds` bounds the whole wait.
`--deadline-seconds` can set a shorter pass on a study run. Local budget
exhaustion preserves durable progress for a later collect.
`capacity_waiting` identifies a prepared job awaiting release, `ready`
identifies the first job or an owned unsent claim, and
`acceptance_uncertain` identifies a create that cannot be safely repeated.

If the installed CLI advertises `anthropic-messages-original-only-v1`,
pass `--original-only` to `batch collect` or `batch resume` to require
original-only execution on an ordinary Anthropic wave seal. The flag works
with `--wait` and `--advance-waves`. Supply it again when restarting an
interrupted command. Each pass checks for a registered retry under the run's
execution lock. The response reports the status captured under that lock in
the last pass. A registered retry returns exit 2 with category `validation`
before credential lookup, provider traffic, or receipt projection. The flag
applies to the invocation. Direct CLI retry authorization and ordinary
collection without the flag retain their existing behavior.

If the CLI also advertises `anthropic-messages-original-audit-v1`, an
original-only `ok` or `partial` response includes `data.original_audit`
(schema version 1) when at least one job has been accepted and every
verified create receipt has been projected into the submission registry.
Its `bundle_id` and `audit_manifest_sha256` identify the V3 provenance bundle the CLI
publishes under ownership for the same pass as the response status.
This can be an empty-result cut while an accepted job is running.
A prepared run with zero accepted jobs returns without publishing a cut.
If a verified create receipt still awaits projection into the submission
registry, the partial response retains that job's acceptance proof and reports
`original_wave_create_recovery_required` in `data.collection.codes`.
Publication resumes after the existing recovery path projects the receipt.
In an extended wait only the pass selected for return publishes the
bundle. Local publication can finish after the transport deadline.
Use `results provenance --bundle-id BUNDLE_ID` and compare the SHA-256
of the returned audit manifest with the supplied digest.

Use each `accepted` job's `shard_id` and `create_proof_sha256` to reopen the
proof offline with `batch create-proof --shard-id` and optionally
`--expected-create-proof-sha256`. Multi-job collection verifies all relevant
creates internally. The collection pin, rubric schedule and proof-pinned
settled-cut publication apply to single-job runs. After all original waves
settle, use the [explicit retry workflow](#retry-eligible-anthropic-messages-batch-expirations)
for verified expirations and attributed server errors on study seals. Historical waves retain their prior expiry-only limits.
Reopen wave cuts by the ID from `results provenance`
and use the comparative crosswalk for comparative runs.
[Wave and collection bounds](native-batch.md#ordinary-anthropic-messages-original-waves)

## Original Anthropic Batch create proof

Use the original run ID, store and preparation seal for an ordinary Haiku or
Sonnet rubric or bounded native comparative batch. Save `data.acceptance` and
`data.create_proof_sha256` when `data.state` is `accepted`.

```bash
judgmentllm batch create-proof --run ID --store STORE --manifest-sha256 SEAL --json
judgmentllm batch create-proof --run ID --store STORE --manifest-sha256 SEAL --expected-create-proof-sha256 PROOF --json
judgmentllm batch collect --run ID --store STORE --expected-create-proof-sha256 PROOF --json
```

The read exits 0 with a versioned `accepted`, `unresolved` or `mismatch` state.
It can verify a committed acknowledgment before acceptance appears in status,
and works offline without credentials or any changes to the run store. Only
the `accepted` state carries a receipt and proof commitment. A missing
acknowledgment stays unresolved, contradictory evidence yields a mismatch,
and unavailable storage can cause a command error. The optional expected
digest compares the accepted identity to a previously saved proof. Both
`collect` (including `--wait`) and `resume` accept the same option. The
collection session checks its job against the commitment before SDK checks,
credential lookup or provider reads. A collection proof mismatch returns
exit 2. A bound collection outcome echoes `data.create_proof_sha256` after
checking the job it will use.
Verify this echo before attaching a saved receipt to the outcome. A local
interruption before the job check can return a partial outcome without an echo.

Use `get_batch_create_proof()` for the offline Python read and
`expected_create_proof_sha256` on the Python collection or resume functions.
Use `results provenance --bundle-id` for an explicitly named audit cut.
[Proof fields and commitment](data-contracts.md#original-anthropic-batch-create-proof-v1)

## Original OpenAI Batch create proof

The same `batch create-proof` command supports ordinary strict native
Responses rubric batches for exact `gpt-6-luna` and `gpt-6.1-terra`.
Supply the original run, store and manifest seal. The command is read-only
and credential-free. Save `data.acceptance` and `data.create_proof_sha256`
from an `accepted` response before supplying credentials for collection.

Pass the digest as `--expected-create-proof-sha256` to `batch collect`
(including `--wait`) or `batch resume`. The owned session verifies the
same original create before credential lookup, checks the receipt
reference before provider reads and echoes the verified digest in
`data.create_proof_sha256`. A disagreement returns exit 2. A partial
outcome before proof admission may omit the echo. Continue to select
result cuts with `results provenance --bundle-id`.
[Proof fields and commitment](data-contracts.md#original-openai-batch-create-proof-v1)

## Retry a saved ordinary managed native Batch

Use the consolidated JudgmentLLM installation for ordinary OpenAI Responses,
Anthropic Messages and Gemini Developer native Batch. Preparation is local and
defaults to explicit retry. Add `--automatic-retry` at preparation to permit
qualifying retries on an advancing resume or wait. Both origins share one
extra physical attempt per original. [Eligibility matrix](native-batch.md#saved-run-retry)

Run these Bash blocks separately after reviewing each response. If R prepared
the run, skip preparation. Use the original directory and run ID from
the rubricLLM `scoring_status()` envelope (`run_id` and `artifacts$store`),
or the comparative `reference$run_id` and `reference$store`. Keep the original R reference and schedule to resume in R.

```bash
run=writing-study
store=./batch-store
batch() { judgmentllm batch "$1" --run "$run" --store "$store" --json "${@:2}"; }
batch prepare --config study.json
batch status
batch submit
batch collect --wait --wait-seconds 120
# Explicitly advance original jobs when needed. This can send jobs.
batch collect --wait --wait-seconds 120 --advance-waves
```

After original settlement, this loop reads every inspection page offline
using `jq`. `data.automatic_retry` is the saved policy. `eligible_explicit`,
`eligible_automatic`, `total` and `reasons` report run-wide counts. Match
the current page's `groups`, `requests` and `candidates` by `request_uid`.
Start the loop again if its cursor expires or evidence changes. An
all-eligible retry needs no pages or selector files.

```bash
inspect_retry() {
  local cursor= page
  local -a position=()
  while :; do
    page=$(batch retry --inspect --page-size 128 "${position[@]}") || return
    jq -e '.data | {automatic_retry, total, eligible_explicit, reasons,
                    groups, requests, candidates}' <<<"$page" || return
    cursor=$(jq -r '.data.next_cursor // empty' <<<"$page") || return
    [[ -n $cursor ]] || break
    position=(--cursor "$cursor")
  done
}
inspect_retry
batch result-cut --scope original > original-cut.json
```

Choose verified original IDs from inspection. An essay ID selects all its
eligible requests on the settled original cut. Verified ineligible requests
stay out of the selection. An unresolved or disputed request in the selection
holds the new essay retry. An essay with only verified ineligible requests
records a no-op. Comparative IDs preserve the original occurrences and
orientations. Supply every ID from `groups[].pair_uids` for a comparative
physical group. For larger explicit selections, `--item-id-file` and
`--pair-uid-file` accept one ID per UTF-8 line. Save the original selector
and retain the original credential for provider actions.

```bash
# Set verified original IDs, or use selection=() for all eligible.
selection=(--item-id 001)
# For comparisons use selection=(--pair-uid occurrence-1 --pair-uid occurrence-2).
batch retry "${selection[@]}"
batch retry --action outcome
# If pending, resume the active operation under the original key.
batch retry --action resume --wait-seconds 120
batch retry --action outcome
```

Keep `data.retry_operation.operation_id`. An identical selection recovers its
frozen operation, including an all-eligible selection. Repeat a settled
selection to retrieve that earlier operation after disjoint work. Use
`--action new` for a later disjoint selection after settlement. If its reply
is lost, repeat the same `new` call with the same IDs.

```bash
# Keep the settled cumulative cut before trying another selection.
batch result-cut --scope cumulative > cumulative-cut.json
inspect_retry
# Only run this after selecting a different verified eligible essay.
batch retry --action new --item-id 002
```

Local status, inspection, outcome and result-cut reads never forward. Plain
collection only reads accepted jobs. Exit 3 can indicate a pending operation
with every job already accepted. Check `data.retry_operation.disposition` and
continue the same operation as needed. Settlement can include failed or
fenced requests. `uncertain_requests` is unresolved acceptance. Preserve the
store and reconcile the saved send without resubmitting. Restore the original
credential when needed. For incomplete groups, return to inspection. If a
retry slot is used, reopen the saved operation. If the original is unsettled,
continue original recovery. An empty eligible set needs no retry.

Keep the returned `data.manifest` and its audit companions. Original and
cumulative cuts have their own bundle IDs and retain scientific membership,
attempts and observed usage. Each physical attempt contributes usage once.
Read `unknown_usage_requests`, `actual_charge_usd` and operation-specific
Gemini cache accounting from the outcome. Unreported usage and charges remain
missing. Earlier named cuts remain readable after later operations.

## Historical provider-specific Batch retry

The following controls apply to their historical seals and installed readers.
They may require the original audit cut, a create proof, or a historical
retry ID. [Current managed workflow](#retry-a-saved-ordinary-managed-native-batch)

## Retry eligible OpenAI Responses Batch failures

Collect the original ordinary Responses run and save the bundle ID from
`results provenance` once all original jobs have settled. Inspect or
explicitly retry using the same store and run ID. The CLI advertises wave
retry support as `openai-responses-wave-retry-v1` in `--capabilities`.

```console
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --inspect --json
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --retry-id RETRY_ID --json
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --retry-id RETRY_ID --request-uid REQUEST_UID --json
```

Inspection returns `data.requests` with stable original request, attempt,
member and task identities and per-request reasons. `verified_expiration`
identifies an eligible physical request. Dispatch rechecks eligibility against
the audit and current local evidence. Repeat `--request-uid` or pass
[`--request-uid-file`](#select-batch-retry-requests-from-a-file) for a subset.
Omit both options to select every eligible request. For original wave runs, larger
selections automatically split into jobs using the saved limits. Use the
original credential. Reconcile and collect an existing retry before
submitting a different selection in that wave run.
Supply `--config` with the original settings when needed to reopen a
minimal-capture run. Optional `--progress-jsonl` emits up to two redacted
progress records on stderr. The version-1 envelope remains one line on stdout.

Without a timed wait, exit 0 means all jobs for this retry ID have verified accepted create
receipts. Save `data.create_receipt`, `data.retry_id`,
`data.retry_shard_id`, `data.bundle_id`, `data.audit_manifest_sha256` and
`data.source_manifest_sha256`. For a partitioned retry,
`data.retry_shard_id` identifies the first job,
`data.retry_shard_ids` lists all retry jobs in dispatch order, and
`data.create_receipt` reports the latest verified acceptance available to
the invocation. Use the named provenance bundle for each individual job's
receipt. `eligible_requests` counts all eligible original physical requests
at authorization. `selected_requests` counts the frozen selection.
`retried_requests` counts the selected requests in accepted jobs.
`successful_requests` counts selected requests whose retry attempts are
complete for every logical task. `remaining_failed_requests` counts the
rest of that selection, including requests still awaiting results.

Exit 3 indicates partial completion. Use ordinary `batch collect` or
`batch resume` to collect verified accepted jobs. Collection can also return
exit 3 while later jobs await dispatch. Repeat the exact retry command with
the original bundle, retry ID and selection to reconcile an
interrupted job or submit the next job once the previous job has settled.
An unresolved acknowledgment keeps the slot held. Exit 2 with
`retry_account_unverified` requires the original configured credential.
After the final collection, publish a new provenance bundle for the combined
attempts. Replay the same retry command to read refreshed counts.

On a V3 OpenAI wave run, `--wait-seconds` can start or resume preparation and
advance a saved selection. Partial registration authorizes no dispatch. Older
seals require a registered multi-job retry for timed advancement. Repeat the
same command with the original bundle, retry ID and UID selection.

```console
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --retry-id RETRY_ID --wait-seconds 600 --json
```

This option accepts a positive overall wait of up to 86,400 seconds.
When a poll makes no progress, the next poll is at least 30 seconds later.
Each pass can collect accepted jobs and advance the same retry ID after
verifying all predecessor releases. Exit 0 means all jobs in the selection
have verified terminal collection. Exit 3 means work remains, for example
when the wait expires or a journaled operation's acceptance is unresolved.
Repeat the same command in a fresh process to continue. Ordinary
`batch collect` and `batch status` do not advance retry jobs. Check
`--capabilities` for `openai-responses-wave-retry-wait-v1`.

The Python functions
are `native_batch.inspect_openai_batch_retry`,
`native_batch.retry_openai_batch` and `native_batch.aretry_openai_batch`.
Both retry functions accept `wait_seconds`.
[Eligibility and transport contract](native-batch.md#explicit-eligible-failure-retry-for-ordinary-responses-batch)

### Select Batch retry requests from a file

Use `--request-uid-file PATH` with `batch retry` or `batch retry --inspect`
for ordinary OpenAI Responses and Anthropic Messages Batch. The installed CLI
advertises `batch-retry-request-uid-file-v1` in `--capabilities`.

```console
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --retry-id RETRY_ID --request-uid-file "selected requests.txt" --json
```

The file must be a readable regular file of distinct original physical
`request_uid` values from the named audit, one per line. The V3 OpenAI route
can select across the run, with file size bounded by the original member count
times the maximum line length. Other seals retain the 16,384-UID and
1,212,416-byte limits. Each line contains `request-` followed by 64 lowercase
hexadecimal digits. Use ASCII or UTF-8 with LF or CRLF line endings and an
optional final newline. A BOM, blank lines, surrounding whitespace, and
duplicate IDs are invalid. Pass the option once and omit `--request-uid`.
The parser reports invalid file input as a validation error with exit 2.

The file supplies the same explicit selection as repeated `--request-uid`.
Dispatch still requires every selected request to be eligible and uses sealed
request order and job limits. The retry journal retains the selection through
the existing authorization record. Keep the same original bundle, retry ID
and UID set for an explicit replay. A caller can regenerate the file at a
different path or use repeated flags with the same IDs. Ordinary collection
and journal recovery use the saved run without the selector file.

## Retry eligible Anthropic Messages Batch expirations

Use the same saved run and store throughout. Collect every original job and
save `data.manifest.bundle_id` from the original-only V3 provenance audit.
Inspect that audit offline before choosing original request UIDs. The CLI
advertises `anthropic-messages-expiration-retry-v1` in `--capabilities`.

```console
judgmentllm batch collect --run ID --store STORE --wait --advance-waves --json
judgmentllm results provenance --run ID --store STORE --json
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --inspect --json
judgmentllm batch retry --run ID --store STORE --bundle-id BUNDLE --retry-id RETRY_ID --expected-create-proof-sha256 PROOF --request-uid REQUEST_UID --json
judgmentllm batch collect --run ID --store STORE --wait --json
judgmentllm results provenance --run ID --store STORE --json
```

For a single-job run, omit `--advance-waves`. For a wave run, use it only
when you want collection to advance original jobs. Once the retry is
registered, use collection without that flag to collect accepted work.

Use `batch retry --bundle-id BUNDLE --retry-id RETRY_ID --json` with the
original configured credential. Omit both selector options to select all
eligible requests. For a subset, repeat `--request-uid` or pass
[`--request-uid-file`](#select-batch-retry-requests-from-a-file). Include
the original `--config` when required to reconstruct the sealed inputs.
`verified_expiration` qualifies across supported Anthropic runs. A study seal
also accepts `verified_server_error` for a screened original `api_error`.
Choose the entire selection before dispatch. For a wave run the executor partitions it in sealed order under
the saved per-job request count and encoded byte limits.

For original waves, `retry --inspect` returns `data.create_proof_sha256`
as the commitment to the ordered set of original job receipts. Pass this
value as `--expected-create-proof-sha256` to pin inspection or retry.
Use ordinary `batch collect --wait` for receipt recovery and collection.
For a single-job pilot run, the proof remains the original job's own
digest, which can also be supplied on collection.

Without `--wait-seconds`, exit 0 means all selected requests have an
accepted retry job. Exit 3 means dispatch is partial. For a partitioned retry, `data.retry_shard_ids`
lists all planned jobs in order. `data.retry_shard_id` always identifies
the first retry job. `data.create_receipt` can include the current or most
recent verified receipt. A named provenance bundle provides each job's
receipt. The retry counts have the meanings described for Responses
Batch above.

Use `batch collect` or `batch resume` to collect accepted work. Collection
can return exit 3 while later jobs await dispatch. Repeat the exact retry
command with the same original bundle, retry ID and selection to recover
a retained acknowledgment or to submit the next job after its predecessor
settles. An unresolved acknowledgment holds the slot without another POST.

For a study seal, add `--wait-seconds` when first invoking or resuming the
retry. For a historical registered multi-job retry, or a registered one-job retry with
explicit UIDs on an original wave seal above 4 MiB per job, add
`--wait-seconds` to the exact command used to register it. Reuse the bundle,
retry ID, UID selection and original create proof option if supplied. The
overall wait accepts positive values up to 86,400 seconds. Exit 0 means all
selected jobs have verified terminal collection. Exit 3 can include a receipt
for the last accepted job while results remain pending. A fresh process can
repeat the same wait. Use the untimed retry command for new selections on
historical seals and for single-job pilot seals. Check `--capabilities` for
`anthropic-messages-wave-retry-wait-v1`.

Open `results provenance --bundle-id BUNDLE` to read the original cut, or
publish a new bundle for the cumulative attempts. After collection, repeat
the retry command to read refreshed counts. The Python entry points are
`inspect_anthropic_batch_retry`, `retry_anthropic_batch` and
`aretry_anthropic_batch`. Both retry functions accept `wait_seconds`.
[Messages Batch retry contract](native-batch.md#explicit-retry-of-ordinary-messages-batch-expirations)

## Settled direct rubric Batch audit

Use `batch collect --publish-settled-cut --expected-create-proof-sha256 SHA256`
with the ordinary OpenAI Responses or Anthropic Messages rubric run.
The option works with bounded collection and `--wait`. When collection
settles successfully, `data.settled_cut` identifies the registered V2 or V3
audit. The preparation manifest and existing collection fields keep their
established meanings.

Reopen with `results provenance --run RUN --store STORE --bundle-id BUNDLE_ID
--settled-audit-sha256 AUDIT_MANIFEST_SHA256 --json`. Use the original store
and the two values from `data.settled_cut`. Verification is local and
read-only. It fails if either identity is missing or if the saved audit
differs from the registered settled cut. Supply `--bundle-id` alone to
select an explicit historical audit. The matching Python options are
`collect_batch(..., publish_settled_cut=True, expected_create_proof_sha256=...)`
and `export_batch_provenance(..., bundle_id=..., settled_audit_sha256=...)`.

## Anthropic Messages Batch study admission

The installed CLI exposes the following sequence to the synthetic admission
harness. Ordinary installations reject study approval and sealed execution
before credential lookup or provider transport. V14 preparation, local status
and exports are available through the usual commands.

```bash
judgmentllm batch prepare --config FILE --run ID --store STORE --json
judgmentllm batch approve-anthropic-submit --run ID --store STORE \
  --manifest-sha256 SHA256 --credential-selector provider=anthropic --json
judgmentllm batch submit --run ID --store STORE --anthropic-study-seal SHA256 --json
judgmentllm batch collect --run ID --store STORE --anthropic-study-seal SHA256 --wait --json
```

The scope requires the exact SHA-256 of the V14 manifest in a private Linux
store and an original native configuration with an explicit
`generation.max_output_tokens`. Supported synthetic scopes include rubric and
[winner-only comparative](native-batch.md#anthropic-messages-native-comparative-preparation)
preparations on the exact study models. Approval returns the version-1 control envelope
with `data.approved: true` and sends no request. The synthetic issuer supplies
the exact job's bounds, an absolute expiry with a UTC offset and the original
approved credential. The expiry is committed with approval and checked before
lookup and before each forward. It caps the per-pass deadline and the overall
extended wait. Each later pass verifies the pinned original create receipt
before credential lookup.
Credential-scoped routing omits the workspace header. An independently
approved workspace-header route supplies the exact ID in memory. Keep
`ANTHROPIC_API_KEY` unset and invoke the console directly.

The Haiku-only keyring fixture uses these same commands. Its private issuer
supplies the exact reviewed local wheel and store identity, one score-only
native rubric row, credential-scoped routing, the already reviewed Secret
Service item and its account, price, input-token and retention evidence. There
is no workspace argument. The fixture checks the exact item and credential
before the create or any receipt-backed read. The ordinary console continues
to reject remote controls before credential selection.

`batch collect` without wait and `batch resume` perform at most one polling
round and collect at most one source. They can repair projection from the
original receipt. Unknown acceptance returns exit 3 without lookup, listing,
or a new create. Submit after a durable intent is rejected. A pending collection
returns exit 3 and may be reopened in a fresh process with the same seal.
The wait deadline includes preflight, and settled collection updates the
durable run status.
Refresh, remote cancel, scientific retry, config and frozen-source overrides
are outside this admission scope.
[Anthropic Batch policy and production gate](native-batch.md#submission-cancellation-and-recovery)

## Gemini Developer Batch execution intent

Offline `validate --config FILE` uses the ordinary Batch compiler for named
caching, compatible newer model IDs, and explicit Batch capacity. It creates
and removes a private scratch catalog on a qualified local filesystem. When
the system temporary directory is unsuitable, validation tries the
configuration directory, the parent of the configured run location, the
input directory, the current directory, and the home directory. If these
locations are unsuitable, the validation report includes a storage issue.
Run validation from a trusted writable local directory or use one for the
system temporary location. Active run storage follows the original managed
filesystem and identity checks.

`batch prepare --enable-remote --config FILE --store STORE --run ID` seals a
V16 execution-intent preparation in a dedicated store. The option is offline.
Without it, Gemini Batch preparation still writes V15. Local status,
`runs cancel` for local stop, and result/provenance exports are available for
sealed V16 runs.

For native Batch rubric output with `gemini-3.5-flash-lite` or
`gemini-3.8-flash`, select `prompt.structured_output: native` and
`prompt.native_mechanism: gemini.generate_content.response_json_schema`.
Use explicit grouped or independent scoring and set `execution.explanations`
as needed. With explanations, `prompt.output_order` accepts `together`,
`scores_first`, and `explanations_first`. Both V15 and V16 can seal the optional
model-specific `generation.reasoning.effort`. Use cache off, non-strict
capabilities and omitted temperature and top-p. For explicit thinking or
separate explanation orders, use configured-credential execution with a
one-job configured V16, V18 or V19 seal.
[Native rubric contract](native-batch.md#explicit-native-rubric-output) ·
[Thinking levels](native-batch.md#thinking-levels)

Both Gemini Developer models also accept offline native comparative preparation
with the same mechanism and `grouping: independent`. Use winner-only forced
choice and inspect original and presented order with `batch crosswalk`.
Comparative seals use the configured-credential route for eligible one-job runs.
[Native comparative contract](native-batch.md#native-comparative-preparation)

### Verify the original Gemini preparation before a submit claim

```console
judgmentllm batch verify-gemini-preparation --run ID --store STORE --config FILE --manifest-sha256 SHA256 --json
```

Pass the saved run ID, explicit store, original staged configuration file and
exact `data.source_manifest_sha256` from preparation. This command verifies a
file-backed, native JSON Schema V16, V18 or V19 seal with one original job. It reopens the
configuration, checks original file content and generation, verifies retained
copies in full capture, and verifies the committed Batch index. The proof
checks that the verified originals, retained objects, manifest and registry
remain stable through a common point in the check. A detected change causes
the check to fail.

For rubricLLM and pairwiseLLM, require exit 0, envelope `schema_version: 1`,
`command: "batch verify-gemini-preparation"`, `status: "ok"`, and an exact string
match for `run_id`. Require `data.preparation_proof_version: 1` and match
`data.store`, `data.config`, and `data.source_manifest_sha256` to the resolved
store and configuration paths and the saved seal. `run_status` and `error` are
null and `artifacts` is empty. On any failure, including an unavailable registry
snapshot, resolve the local problem before creating the permanent submit claim.

The check uses a file-preserving registry snapshot and leaves store files and
SQLite sidecars untouched. It reads no credentials and performs no provider
operations. Success is a point-in-time preparation check. Submit still
revalidates the inputs under its executor owner and applies its credential,
dispatch and recovery rules. Keep the permanent claim after invoking submit.

### Submit and recover with a configured Gemini credential

Use `batch prepare --run ID --store STORE --config FILE --json` for a new
native JSON Schema study. Gemini partitions the input at 5,000 requests or
32 MiB per job by default. The `--max-job-requests` and
`--max-job-input-bytes` options can raise the limits to 25,000 requests and
128 MiB. Pass `data.source_manifest_sha256` as `--gemini-developer-seal`
or `--gemini-vertex-seal` when invoking a remote control. The seal identifies
the backend as well as the exact local preparation.

Use `batch collect --wait` for accepted jobs, or add `--advance-waves` to
authorize further original submissions. A local `batch status --original-job-offset N`
lists the next page. `batch retry --inspect --bundle-id ID` reads candidates
from the named audit. On a new managed retry seal, `batch retry --inspect`
reads verified terminal dispositions and `batch retry --action resume`
continues the saved operation. Verified codes 13 and 14 support explicit
retry. A sealed opt-in permits automatic retry for code 14. Older Gemini
Developer seals retain original recovery and named candidate inspection.
[Study Batch workflow](native-batch.md#study-scale-gemini-batch)

#### Historical one-job Developer seals

For native JSON Schema rubric and forced-choice comparative runs that seal
exactly one job, use the configured Developer credential with
`--gemini-developer-seal`. Obtain `SHA256` from `data.source_manifest_sha256`
in the JSON output of prepare or local status. Install google-genai 3.5.0
and HTTPX2 2.16.0. Set `GOOGLE_API_KEY` or `GEMINI_API_KEY` in the process
environment. The ordinary Gemini precedence applies, with `GOOGLE_API_KEY`
selected first.

V19 has an 8 MiB result File allowance and supports streaming records up to
512 KiB each. Its one job has up to 16 members and 16 MiB of input. V18 has
a 128 KiB aggregate File and 64 KiB record limits. Use the saved run's exact
seal for configured controls.

```bash
judgmentllm batch submit --run ID --store STORE --gemini-developer-seal SHA256 --json
judgmentllm batch status --refresh --run ID --store STORE --gemini-developer-seal SHA256 --json
judgmentllm batch collect --run ID --store STORE --gemini-developer-seal SHA256 --json
judgmentllm batch resume --run ID --store STORE --gemini-developer-seal SHA256 --json
```

The Python controls accept `gemini_developer_seal`. Use `--config FILE` if
reopen requires the original RunSpec. Use the original credential source and
value on each remote control. Submit can bill for one job. Resume recovers a
retained acceptance and continues collection from the original Job and output
File. After an uncertain create with no retained acknowledgment, local status
shows an unresolved operation and further controls leave it unresolved. Local
status and provenance reopen are credential-free. If collection returns
`collection_budget_unfit`, use the same run and seal with a larger
`--max-io-steps` budget or a longer `--deadline-seconds` for V19. The default
1,024 steps cover a V19 pass's step reserve. Allow time for a complete
download, confirmation and local import. A
result-row cap controls how many members are imported per pass and can
require another download on the next pass.

If V19 reports `collection_retry_download_required`, use a fresh collection
invocation for the same run, original seal and configured credential:

```console
judgmentllm batch collect --run ID --store STORE --gemini-developer-seal SHA256 --gemini-retry-download --json
```

The Python option is `gemini_retry_download=True` on `collect_batch` without
wait. This admits one download at the paused frontier. If it is interrupted,
repeat the explicit command after resolving the interruption. Normal
collection resumes its automatic allowance after verified EOF or another
member checkpoint.
[Configured execution contract](native-batch.md#configured-credential-execution)

### Linux keyring approvals

The installed CLI supports sealed controls for a one-shard V16 run in an
owner-only Linux store, with access to the same unlocked GNOME Secret Service
session as the original approval. Install the verified wheel with the
`gemini-batch-keyring` extra for google-genai 3.5.0, HTTPX2 2.16.0,
SecretStorage 3.5.0 and Jeepney 0.9.0. Local preparation, plain status
and local exports work with the core install. Pin the wheel by source commit and
SHA-256 and verify the public command and V16 manifest against that artifact.

Create the store with mode `0700` before preparation. The owner, with separate
live authorization, can record one local approval for the exact manifest and
a single unlocked `provider=gemini` item. Run
`judgmentllm batch status --run ID --store STORE --json` and use the file path
in `artifacts.manifest`. Compute `SHA256` with
`sha256sum -- /path/to/manifest.json` and use the first field of the output.
The approval command accesses the local keyring and performs zero provider calls.

```bash
judgmentllm batch approve-gemini-submit \
  --run ID --store STORE --manifest-sha256 SHA256 --credential-selector provider=gemini
```

With `--json`, successful approval returns the version-1 control envelope with
`command: "batch approve-gemini-submit"`, `status: "ok"`, the run ID,
`data.approved: true`, null `run_status` and empty `artifacts`. Prerequisite
failures use the standard error envelope and safe stderr diagnostics. Approval
records the grant and carrier without advancing job state.

Use `--config FILE` when reopening requires the original RunSpec. Run approval
and sealed controls with `GOOGLE_API_KEY` and `GEMINI_API_KEY` unset. The
checkout-only approval spelling uses the same service and grant format.
After approval, run `judgmentllm batch submit` directly with the same `--run`,
`--store` and `--gemini-keyring-seal SHA256`. This separate operation may bill for
one shard. Use the same arguments for `judgmentllm batch collect --wait`. The
Python control functions accept `gemini_keyring_seal`.

`status --refresh` followed by `collect` also works for a ready job. Resume
uses the original receipt in the original store. Keep the original keyring item,
service owner and session bus. Submit checks the sealed SDK and HTTP runtime
before recording the upload intent. An incompatible or missing runtime returns
`unsupported_capability` with exit 2 and leaves the approval available for an
explicit submit after the local runtime is corrected. The upload intent
consumes the approval. Interruption
after that intent and before an acknowledged create may leave the run without a
recoverable job. Repeating approval is rejected, and repeating submit sends
no new mutation. Remote cancel and task retry stay disabled.
[V16 contract](native-batch.md#gemini-developer-batch-synthetic-lifecycle)

### Recover a managed result publication

Managed Decisions publication binds a sealed cut to the original run and
destination before exporting. Repeat `results publish-decisions --snapshot`
at the same destination to use that cut again. Use `--recover` to require an
existing binding and fail if no cut was selected. Publish to a different
destination to select a newer snapshot. An explicit `--cut-id` must agree
with any existing binding for the destination.

For managed generative live runs, `results provenance --bundle-id` verifies
the exact previously published bundle in the original store. The bundle's
result high-water mark keeps the normalized result export on the same cut.
Both operations are local and use no provider credentials.
