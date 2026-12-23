# Data contracts and scoring semantics

## Installed backend identity v1

`installed-identity --json` returns these fields in `data`.

| Field | Contract |
|---|---|
| `installed_identity_version` | Integer `1`, the schema of this identity record. |
| `package_version` | The installed JudgmentLLM version string. |
| `package_payload_sha256` | A 64-character lowercase hexadecimal digest of the wheel's recorded `judgmentllm/` payload. |
| `named_batch_audit_verification` | An object with integer `schema_version: 1` and `audit_schema_versions: [1, 2, 3, 4]`. |

The payload digest uses the wheel installer’s `RECORD` metadata. The version-1
hash input is `[1, "judgmentllm-wheel-payload-v1", files]`, where `files` maps
packaged `judgmentllm/` paths to their `sha256=...` values from `RECORD`. Use
compact UTF-8 JSON with sorted object keys, no ASCII escaping, and SHA-256.
Installer-added bytecode without hashes, console launchers and distribution
metadata fall outside the digest. The digest is stable across installation
locations and rebuilds that preserve the recorded package paths and bytes.

Named Batch audit verification protocol 1 refers to the local
`results provenance --bundle-id` verifier for audit schema 1 (native mock V12),
2 (OpenAI V13), 3 (Anthropic V14), and 4 (Gemini Developer V16). It reopens the
named cut against the original store, checks the seal and retained companions,
and applies the route's additional evidence checks. OpenAI V2 also requires the
[registered original publication cut](native-batch.md#verify-a-saved-openai-batch-audit).
The protocol advertises which formats the executable can verify. The verifier
still determines whether each particular store and bundle pass those checks.
The private Gemini V17 Developer-wire fixture also uses audit schema 4.
Its seal explicitly carries the 131,072-byte result File limit, and its
File and EOF records use the tags `gemini_batch_file_v2` and
`gemini_batch_eof_v2`. V16 keeps the original evidence tags and 65,536-byte
limit. V17 stores and named cuts require a V17-aware reader.

The fingerprint identifies the packaged file hashes declared by the build.
Use the external [distribution audit](distribution-policy.md) to associate it
with a reviewed source commit, source archive and exact wheel SHA-256. Verifying
the original wheel, installed file integrity, dependency versions, or the
trustworthiness of the executable requires separate evidence.

## Grouped Decisions bound preparation v1

For sealed V4 preparation of an eligible Decisions rubric, grouped OpenAI
comparative run, Gemini comparative run, eligible Jev comparative run, or
independently scheduled live `mock/synthetic` comparative run with `pairs`,
CLI envelope 1 contains
the caller's `run_id`, the resolved
`artifacts.store`, and
`data.preparation` with `preparation_version: 1` and
`source_manifest_sha256`. The field is available in prepare and status replies
and in replies from an admitted start. The digest is the executable manifest's SHA-256.
It matches the `source_manifest_sha256` in the verified snapshot and, for runs with
explicit pair presentations, in the occurrence bundle.
Run status and submission certainty use their existing fields and semantics.
For OpenAI rubric scoring in either grouping mode, start and resume can use the
registry seal directly. If the caller supplies an expected seal to start, it
must match the original. For Gemini rubric and comparative scoring and Jev
rubric and comparative scoring, and for synthetic comparative scoring, the caller must supply
the original seal to `runs start` for execution and recovery.
The V10 and V11 manifests, registry attempt identities and physical receipts use their
existing encodings.

Executable Decisions manifests 8–11 support an optional commitment to the resolved store path,
the creation timestamp of the reserved run, and the device and file identifiers
of the store directory and `registry.sqlite3`. Preparation reads these
identifiers before reserving the run ID and checks them again under executor
ownership. On Windows the registry identifiers come from an open file handle.
Bound start also rechecks the binding under executor ownership.
Identity-preserving in-place rollback remains
outside this check. The rest of the seal commits the original file bytes,
exact typed specification, route, execution mode and settings, and the initial
transport index and order. For rubric scoring this preserves the original
questions, level order and numeric coding. For comparisons using `pairs`, the
seal commits the prepared source rows and ordered singleton attempts. For
comparisons using `pair_presentations`, the
[occurrence crosswalk](#grouped-decisions-occurrence-crosswalk) is the public
ordered schedule, including its initial attempt IDs.

## Decisions preparation binding v1

`plan --preparation-binding --json` adds `data.preparation_binding` to the
successful version-1 plan envelope for a RunSpec V4 file.

| Field | Contract |
|---|---|
| `binding_version` | Integer `1`. |
| `provider` | The effective provider string, for example `gemini`. |
| `endpoint` | The effective endpoint string, for example `decisions`. |
| `config_sha256` | The SHA-256 of the exact root configuration file bytes captured in that plan, encoded as 64 lowercase hexadecimal characters. |

All three `runs prepare` expectation options are required when any is supplied.
Preparation compares the strings to the resolved route and the digest to the
captured configuration bytes used to load the specification before any run
reservation. The existing source verification carries that capture into the
sealed preparation. A change to file formatting alone changes the digest.
The digest covers the root file. Referenced sources are still captured and
verified by preparation and committed in the existing seal. All existing route
eligibility, preparation identity, proof, and start checks also apply.

An initial route or digest mismatch returns `validation` before reserving
the run ID. A source-integrity failure during verification after reservation
returns `execution` and can leave a `created` record without a committed seal.
That record retains its run ID and cannot produce a preparation proof.

Plans without the binding option omit the field. Preparation without
expectations uses the existing contract. A binding carries no execution authority.
[CLI commands](cli-spec.md#verify-the-route-before-preparing)

## Grouped Decisions preparation proof v1

`runs prepare-identity` returns `data.preparation_identity_version: 1` and an
opaque string `data.preparation_identity` in CLI envelope 1, with the selected
`run_id` and resolved `artifacts.store`. The public identity commits a fresh
nonce, the run ID and the original store directory and SQLite registry
objects. It uses their device and file IDs and creation timestamps. The
creation timestamps distinguish ordinary recreation that reuses file IDs.
Proof is unavailable if the filesystem cannot supply these identifiers.

`runs prepare --preparation-identity` verifies that binding before reserving
the run ID and again under ownership. The exact accepted preparation commits
the identity in the `preparation_identity` field of the executable
manifest. Bound rubric, Gemini comparative and synthetic comparative preparation
require this field. OpenAI rubric
preparation generates it locally when a caller does not supply one. Historical
manifests without the field retain their original encoding. The identity is
covered by the same SHA-256 seal as the source bytes,
resolved configuration and ordered initial transport attempts. The existing
bound-start commitment still binds the run's registry creation timestamp and
store objects. Bound start checks both commitments under executor ownership
when the optional identity is present.

`runs preparation-proof` verifies the supplied identity against the current
store objects, the canonical manifest, its registered immutable artifact and
the committed registry seal. It reads the registry and any WAL from verified
open file handles into a private snapshot. SQLite recovers committed frames
and rebuilds its WAL index on the snapshot when the original SHM is absent.
If the file identities or the snapshot's consistency cannot be verified, the
query fails. The successful envelope contains
`data.preparation_proof_version: 1`, the matching
`data.preparation_identity`, and `data.source_manifest_sha256`. All IDs and
digests are strings. An error carries no proof. The query reads neither
original inputs nor provider credentials. A proof establishes the local
preparation seal, including after an interrupted start with unresolved
submissions. The ordinary checks for the original input files, ordered
requests and execution still apply. A receipt without a caller-saved identity
cannot prove which prepare invocation committed. The OpenAI rubric
start workflow can use the committed run selected by its ID and store.

This is evidence from a trusted local writer and filesystem. An
identity-preserving rollback of the registry or volume to a valid sealed
state can reproduce the proof. The check establishes no freshness against
such a rollback, deliberate in-place rewriting of the registry and sealed
artifacts, or a filesystem that fabricates object identities. It cannot
establish that a missing seal means no preparation was ever accepted.

## Prepared request preview v1

The `templates preview --prepared --json` envelope uses
`data.prepared_request_preview_version: 1`. Consumers should check the outer
envelope status, the preview version and the availability before reading a
request. On `exact`, the report includes provider, endpoint, model, mode, task
kind, the local `wire_format` protocol and the ordered `requests` array.

Each entry is one initial physical request. It includes request and attempt
IDs, ordered logical tasks, exemplars, dependency and membership commitments,
and the available response-record commitments. `prompt` and `payload` give the
SHA-256 and byte length of the artifacts. UTF-8 encoding the decoded
`payload_text` string yields the exact prepared body. Hash that string's bytes
before parsing it as JSON, since reserializing can change order or escaping.
Inspection uses `preparation_run_id: "preview"`. Use the same
configuration, sources and run ID to compare attempt IDs with a separate local
preparation.

| Prepared route | Body and available evidence |
| --- | --- |
| RunSpec V4 OpenAI Decisions (`decisions`), TypeSafe Jev (`systemone`) and Gemini Decisions (`decisions`), in supported live and bulk-live configurations | `output_format` is `native_questions`. UTF-8 encoding `prompt_text` yields the retained prompt artifact, a display that joins the shared input and ordered question instructions with blank lines. In the exact provider body in `payload_text`, the shared input is under `input` (OpenAI and Gemini) or `state` (Jev), separate from the question instructions. OpenAI uses a named question array. Jev and Gemini use keyed question objects. The `decisions` partition includes the commitment version and digest, shared-input hash and length, question order and names, explicit numeric scale mappings, and pair identity and orientation for Choice. Map `choice_aliases` in order to each question's `pair.presented_order`. Rubric questions have a null pair and Choice questions have an empty scale mapping. `batch_member` is null. |
| RunSpec V3 OpenAI Responses native Batch rubric scoring on `gpt-6.1-terra` or `gpt-6-luna` within the [CLI inspection scope](cli-spec.md#offline-prepared-request-preview) | `wire_format` is `openai-native-batch-v1` and `output_format` is `native_json_schema`. UTF-8 encoding `prompt_text` yields the exact prompt. Parse `payload_text` to inspect the provider body and its native schema under `text.format.schema`. `batch_member` includes the bounded preview plan's `shard_id`, `member_key` (the Batch `custom_id`), zero-based run `position`, `row_sha256` and `row_bytes` for the complete framed JSONL row including its newline. `decisions` is null. |
| RunSpec V3 exact OpenAI Responses comparative or Anthropic Messages rubric or comparative native Batch, within the [CLI inspection scope](cli-spec.md#offline-prepared-request-preview) | Native rubric and forced-choice entries include an optional `cache` object at version 1. Each protected marker has the prefix hash and byte length, a cohort digest, the number of matching physical requests in the bounded preview, optional token estimates and warnings. A warning can identify multiple real cohorts under the same marker name. The request body is exact. Anthropic uses `wire_format: anthropic-native-batch-v1` and a framed `{custom_id, params}` member, without the enclosing create-body array. A comparative entry includes its original and presented order and positional aliases. The cache objects contain offline candidate evidence, not provider qualification or observed usage. |
| RunSpec V3 Gemini Developer GenerateContent native Batch rubric or forced choice within the [CLI inspection scope](cli-spec.md#offline-prepared-request-preview) | `wire_format` is `gemini-developer-batch-preparation-v1` and `output_format` is `native_json_schema`. UTF-8 encoding `prompt_text` gives the exact prompt. The parsed body contains `contents` with the `user` role and the native rubric or winner schema under `generationConfig.responseJsonSchema`. Map `batch_choice.choice_aliases` to `batch_choice.presented_order` by position and use `original_order` for the source orientation. The task supplies the scheduled `pair_uid`, `pair_id` and criterion. `batch_member` identifies the complete keyed JSONL row, including its newline, and `decisions` is null. |

`minimal_capture` means the configured capture policy did not retain request
bytes. `withheld` means the offline screen flagged a recognizable credential or
private path, or reached its screening limit. The Batch previews screen
assessment inputs for the complete bounded plan in both capture modes and write
no preview store.
Both statuses return an empty `requests`
array and null route and preparation metadata. The screen checks common
credential forms and POSIX, Windows, UNC and file-URI paths in the selected
output, including paths delimited by Markdown backticks or typographic quotes
and colon-delimited Windows drive and backslash UNC paths. It checks decoded
JSON values and keys. It does not resolve credentials
or establish that arbitrary source text is free of secrets. The view omits
source and artifact paths, HTTP headers, runtime credentials and remote or
SDK-generated envelopes. For exact previews, `storage_estimate.location`
separately names the intended local run store. The Batch previews expose the
body and the row commitment.
Native schema projection and matching wire commitments establish
offline compilation only. Provider acceptance, usage and output observations
are outside this evidence. The view inspects initial preparation. Reopening
stored runs and inspecting retries are outside v1.

Unsupported routes include native Batch outside the modeled inspection scopes,
generative live and bulk-live,
and mock Decisions. New routes
require evidence against their own authoritative artifacts.

## Prepared Batch occurrence crosswalk

The [offline Batch crosswalk](native-batch.md#prepared-comparative-occurrence-crosswalk)
has `crosswalk_version: 1`, `run_id`, `source_manifest_sha256` and
`presentation_version`. Each row contains `pair_uid` (the scheduled occurrence
ID), `pair_id`, `trait_id`, two ordered item-ID arrays (`original_order` and
`presented_order`), `task_id`, `request_uid`, `attempt_id`, `attempt_number`,
`shard_id` and `member_key`. All IDs are strings. Revision 2 interprets
`essay_01` and `essay_02` as the first and second entries of `presented_order`.
Revision 1 uses original item IDs on the wire.

An intentional repeat has its own `pair_uid` even when the criterion and both
orders match. Retries keep the original occurrence, task and request IDs. Join
to normalized results by run and attempt ID or to Batch audit members by run
and member key. Use IDs for joins across files. Rows follow committed Batch
preparation order, with committed retry members after the originals.

### File-backed Batch occurrence crosswalk

`batch crosswalk --file --json` uses CLI envelope version 1, with `run_id`
in the envelope and the local absolute JSONL path in `artifacts.crosswalk`.
Its `data` has `crosswalk_file_version: 1`, `row_schema:
"batch-occurrence-link-v1"`, `source_manifest_sha256`,
`presentation_version`, `row_count`, `file` and `audit`.
The `file` artifact identity has `sha256`, `byte_length`, `media_type`
(`application/x-ndjson`) and `relative_path` under the original run directory
or the explicitly supplied `--destination` directory.
The file has one UTF-8 JSON object per LF-terminated line. Each object has
exactly the version-1 inline row fields and follows the same committed order.
Verify the byte length and SHA-256 over the file as written, and check the
number of decoded rows against `row_count`. Save the descriptor with the file
when retaining it for a later consumer.

By default the descriptor captures the observed committed membership and
`audit` is null. With `--bundle-id`, `audit` contains the named `bundle_id`,
`manifest_sha256` of the exact audit manifest bytes, and its `cut` including
the result high-water mark. The command verifies the saved audit in its
original run store and checks its ordered prepared member identities against
the sealed schedule and registered membership. Members with no results are
included. A retry committed after that cut is absent when reopening it.
Join results and membership using the same run, seal and audit identity,
then join rows by attempt ID.

The JSONL is published as an immutable content-addressed object after all
row and snapshot checks succeed. The export writes no registry records or
audit references. An interrupted process can leave a private staging file
or a complete object whose descriptor was never returned. Successfully
repeating an export of the same membership gives the same file identity.
The inline crosswalk, run manifests, registry, normalized results and saved
audits retain their existing formats.

### Verified comparative Batch result cut

`batch result-cut --json` returns a version-1 control envelope with
`run_id`, null `run_status`, and these fields in `data`.

| Field | Contract |
|---|---|
| `result_cut_version` | Integer `1`. |
| `reader` | The installed backend identity v1. Its payload digest equals the requested reader pin. |
| `audit_manifest` | The verified, existing native Batch audit manifest, with its original schema version, explicit bundle ID, cut watermarks, and companion file identities and counts. |
| `crosswalk` | The existing version-1 file descriptor. Its `audit` binds the membership to the bundle ID, exact audit manifest SHA-256 and cut. |

The envelope's `artifacts.store`, `artifacts.audit_manifest` and
`artifacts.crosswalk` give local absolute paths. Audit companion paths are
relative to the original run directory containing `batch/audits/`. The
crosswalk path may refer to an explicitly supplied separate directory.
The result-cut response carries only metadata. Read the existing result and
audit files by their declared byte identities. Join normalized results to
the crosswalk by run and attempt ID, and audit members by run and member key.

Save the run and seal from preparation or acceptance. Separately save the
bundle ID, exact audit manifest SHA-256 and reviewed reader identity from
successful cut verification. Two cuts may share the same crosswalk bytes
and source seal while having different audit identities and result watermarks.
A zero-result audit can prove an empty cut, including its prepared membership.

## Original Batch terminal outcomes v1

The [terminal outcomes command](cli-spec.md#export-original-batch-terminal-outcomes)
returns `terminal_outcomes_version: 1`, `provider`, `bundle_id`,
`audit_manifest_sha256`, `cut`, `row_schema: "batch-terminal-outcome-v1"`,
`row_count` and a content-addressed `file` descriptor in `data`. The descriptor
commits the SHA-256 and exact byte length of the JSONL named by
`artifacts.terminal_outcomes`. The export allows up to 1,000,000 records,
512 MiB total, and 4,096 bytes per record including the newline. A bound
failure returns an error before publication. A verified empty result
publishes a zero-byte file with zero rows.

Join each record by the envelope's run ID and its `request_uid`, `attempt_id`,
or audit `member_key`. Only attributable provider failures and confirmed
cancellations for original attempts can produce a row. Pending, missing,
withheld, and successful members and follow-up attempts have no row.

| Field | Evidence |
| --- | --- |
| `outcome` | JudgmentLLM's label `provider_error`, `expired`, or `cancelled`. |
| `provider_code` | OpenAI Responses `batch_expired` or `invalid_json_line` from an owned original category commitment. Anthropic Messages `api_error` or `invalid_request_error` from the exact bound category. Gemini Developer uses the integer RPC code in the screened result index. |
| `provider_reason` | The Anthropic outer result token `errored`, `expired`, or `canceled` from the committed receipt. |
| `provider_message` | Null. These original evidence paths retain no verified message for this public projection. |
| `judgmentllm_diagnostic` | Fixed JudgmentLLM label `INTERNAL (13)` or `UNAVAILABLE (14)` derived from the verified Gemini RPC code. Null for other codes and providers. |

Gemini Developer binds the result index to the pinned audit controls, exact
terminal status bytes, accepted job, generated File and member receipt.
Absent and unsupported categories stay null. A source or member conflict can
withhold diagnostics when reopening the cut. A disputed private failure
category can leave the retained terminal row available with a null code.
Receipt and audit schemas, result companions, and named cut identities keep
their existing versions. Eligibility uses the separate retry inspectors.

## Verified original rubric Batch schedule

`batch rubric-schedule --json` uses CLI envelope version 1. The envelope
contains the original `run_id`, null `run_status`, and local paths in
`artifacts.rubric_schedule` and `artifacts.audit_manifest`. The `data` fields
are `rubric_schedule_version: 1`, `row_schema: "batch-rubric-task-v1"`,
`requested_model` from the seal, `row_count`, `file`, and `audit`.
The `file` identity gives the byte length, SHA-256, NDJSON media type and
path relative to the destination. The `audit` has `schema_version: 1` and
contains the selected `bundle_id`, exact audit manifest `manifest_sha256`, and `cut`, including
the original `source_manifest_sha256` and result high-water mark. This
descriptor and row schema apply to OpenAI Responses audit V2, Anthropic
Messages audit V3 and configured Gemini Developer audit V4. Gemini adds
`audit_manifest`, the existing V4 manifest verified in the same operation,
and `create_receipt_sha256`, the digest of the bound original named create
receipt. The Gemini additions also appear in the Python descriptor.

Ordinary OpenAI and Anthropic waves return `rubric_schedule_version: 2` with
the same row schema and the verified `audit_manifest` from their provider,
V2 for OpenAI or V3 for Anthropic. The descriptor adds
`cut_kind` (`original` or `combined`) and `disposition` (`partial`,
`settled`, or `unknown` when conflicting source evidence prevents
settlement). A combined cut includes retry jobs admitted to the audit.
Settlement is based on the named audit's watermarks and evidence. The
original schedule bytes are shared across original and combined cuts.
An exhausted source can account for a withheld position through its
withholding marker and committed cursor step. That position supplies no
score and prevents settlement. The reader verifies each exhausted source
even when another source is incomplete. Source conflicts recorded by the collector
make the affected named cut's disposition `unknown`. An Anthropic combined
cut includes all retry shards registered at its cut, even if some are still
awaiting acceptance. A wholly missing original job still contributes its
sealed tasks to the schedule. Historical single-job Anthropic cuts keep the
version 1 schedule descriptor and the original-only scope.

The UTF-8 JSONL contains one row per original logical assessment in sealed
essay, group and trait order. Each row has these fields.

| Field | Meaning |
| --- | --- |
| `task_id` | Stable logical rubric task ID. |
| `item_id`, `trait_id` | Original essay and trait IDs, preserved as strings. |
| `request_uid`, `shard_id`, `member_key` | Original physical request and prepared Batch member. Grouped traits share these values. |
| `score_requested`, `explanation_requested` | Boolean request flags. A rubric score is always requested on this route. |

Save the descriptor with the JSONL and verify the byte length, SHA-256 and
row count when reading the file. Use its named audit and original run to
join results on `task_id` and `request_uid`. The schedule's `member_key`
identifies the original member. Attribute each result to its own physical
attempt through the verified audit members and their result IDs. A task
without a result row remains in the planned
denominator. The schedule has no condition field on this route. Different
cuts of one run can share schedule bytes while carrying different audit
identities.

For scientific coverage, admit a score from a `complete` normalized rubric
result with a primary score. Count a nonblank explanation on an admitted
result against the plan only when the plan requested it. Keep each
physical member's usage once, including for grouped scores. A reported
zero is a known value and a null counter has no reported value at that cut.
An unresolved member supplies no retry eligibility evidence.

## Original live rubric assessment schedule

For a sealed V3 original-only rubric run in ordinary or managed bulk-live,
`results provenance` adds `assessments.jsonl`. Each `schema_version: 1` row links `item_id`,
`trait_id`, `task_id` and `request_uid` in original preparation order. The
backend verifies the source index, each original request and membership,
and the initial transport digest. The file includes planned work with no
result. Use the `artifact` digest, byte length and `rows` count in the
provenance manifest to verify the file. Its distinct bundle identity keeps
previously published two-file bundles intact.

Join this schedule to the ordered `physical.jsonl` members using
`request_uid` and `task_id` within the same bundle. Keep `attempt_id` for
the join to canonical results selected at the manifest's result high-water
mark. Verify both response and trait identity against the plan and compare
the member's `result_sha256` with the normalized-result digest. A missing
result link represents an assessment with no recorded result at that cut.
Unsuccessful result records remain available. Physical-attempt usage and
submission evidence stay separate from the scientific assessment rows.

## Comparative live occurrence crosswalk

For V3 comparative managed bulk-live and ordinary live, `results provenance`
adds `occurrences.jsonl` when the sealed executable manifest has a verified
initial generative transport index (manifest versions 3–7). Each version-1
row contains `task_id`, `request_uid`, and a `pair` object with `pair_uid`,
`pair_id`, `trait_id`, original left and right item IDs, `original_order`,
`presented_order`, `source_pair_uid`, `repetition_index`, `is_reversal` and
`reversal_group`. IDs are opaque strings. The file contains one row per
planned occurrence in sealed schedule order, including unsubmitted work.

The immutable provenance manifest commits to the companion's SHA-256, byte
length and row count along with the physical companions, `run_id`,
`source_manifest_sha256`, and the event, result and usage high-water marks
from the same local snapshot. Join each physical member to its occurrence by
`request_uid` and `task_id` within that bundle. A retry shares those identities
and has its own `attempt_id`, `attempt_number` and disposition in the physical
file. An intentional repeat or reversal has its own `pair_uid`, including
repeats with identical item orders. A member with null `result_seq` and
`result_sha256` still identifies the scheduled occurrence.

For members with results, use the bundle's result high-water mark to export
canonical JSONL. Join by run, request, attempt and task IDs. The member digest
is SHA-256 over the canonical UTF-8 JSON envelope `[1, "normalized-result", record]`
with sorted keys, compact separators and no trailing newline. The sequence is
a registry cursor, so consumers should use the IDs for joins. Usage is
recorded once per physical attempt. Ordinary live reports `generative_live`,
preserves the stored usage (including `unknown` invocation kind where
recorded), and has null reservations. Bulk-live retains its physical records
and `generative_bulk_live` kind. Its occurrence-enabled bundle uses a new
ID domain so previously published two-file bundles retain their identities.

The crosswalk requires the committed source and transport indexes, and can
be exported after the original inputs have been removed. Historical or
synthetic preparations without the required transport index retain their
existing provenance availability and carry no occurrence crosswalk.

## Grouped Decisions occurrence crosswalk

`results provenance --run RUN --store STORE --include-occurrences --json`
publishes a Decisions report and bundle manifest version 5 for sealed V4 runs
with explicit pair presentations (executable manifest versions 8–11).
The corresponding Python keyword is `include_occurrences=True` on
`export_run_provenance` and `export_decisions_provenance`. Ordinary Decisions
exports retain their existing versions and bundle IDs. Version 5 has its own
bundle ID domain and declares the existing physical and question row versions.

The fifth file, `occurrences.jsonl`, contains one `occurrence_version: 1` row
per planned logical judgment, in sealed request order and then original
question order. Each row has the original physical `identity`, `task_id`,
`question_key`, `source_presentation_id`, `presentation_id`, and the same
`pair` structure used by the question companion. In `pair`, `source_pair_uid`
identifies the declared criterion member and `pair_uid` identifies the
individual occurrence. The structure also retains `pair_id`, `trait_id`,
original left and right IDs, both item orders, `repetition_index`,
`is_reversal`, and `reversal_group`. Same-order repetitions have distinct
occurrence IDs. IDs are opaque strings.

The bundle commits the schedule's hash, byte length and row count together
with the question and physical files, exact run and executable manifest hash,
and one result, usage and event cut. Join an original question by
`identity`, `task_id` and `question_key` (`question.task_id` and
`question.key` in the question row). Join physical evidence by `identity`.
A retry question joins the planned occurrence by run, request and task IDs,
and has its own physical identity. Export normalized results at the bundle's
`result_high_water_mark` and join by run, request, attempt and task IDs.
Usage remains on the physical attempt.

The schedule includes unsubmitted work and is identical across result cuts
of the same run. Export verifies the saved presentation source binding and
matches its complete ordered projection to the sealed original receipts and
request and attempt membership. It repeats these checks before returning a
previously published bundle from the same cut. This read uses the presentation
index and sealed receipts without scanning the response index or opening the
original input files. The occurrence-enabled export fails if the required
sealed evidence is absent or inconsistent. Use the published manifest's file
identities when reopening a saved bundle. Export only reads run state and
publishes local audit artifacts.

## Historical full-snapshot path identity

Sealed storage-schema-3 preparations using executable manifest 2 and RunSpec 2
may retain producer-normal POSIX path spelling when inspected on Windows.
The private reader checks only the declared input, pair, prompt and output path
leaves against their expected native representation. Every other typed field and
the complete projected canonical document must still match the original bytes.
The manifest/specification hashes, immutable objects, database seal, schema,
package, generation and provider checks remain authoritative. Native writers,
public `Path` fields and canonicalization versions are unchanged.

This proof applies only when native typed manifest canonical bytes differ from
the verified sealed artifact. Canonical-exact earlier protocols retain their
ordinary restoration and integrity checks, including explicit snapshot support;
foreign provenance alone does not select the special wire proof.

Inspection reads manifest metadata only. Foreign originals are unavailable and
their consumer-filesystem aliases are never traversed. Only an explicit sealed
full frozen-snapshot reopen may use verified retained source artifacts, recording
the existing operation-scoped authorization with the original manifest identity.
Minimal capture, implicit reopen, unsupported foreign dialects, incomplete seals
and damaged snapshots fail closed. Prior snapshot authorization is not permission
for a later operation. This reader establishes no new transport capability.

## Historical V12 native Batch inspection

On Windows, `get_run`, `get_batch_status` and `export_batch_provenance` with
an existing bundle ID can inspect sealed schema-4, full-capture V12 mock Batch
archives produced on POSIX. Both a run ID and an absolute run directory are
supported. The reader checks the original canonical bytes, including the input
and pair path spellings, against the registered object and database seal.

Named V1 audit reopen verifies the original seal, registered bundle, recomputed
bundle ID and all 11 retained companions for both full and minimal V12 runs.
Named Batch audit resolution and reopen use preserved SQLite snapshots. The
original database, WAL and SHM files retain their bytes and existence.

Foreign V12 source provenance blocks preparation reopen, execution, retry,
local stop, remote cancel and new result or audit publication before writable
setup. This also applies before a seal exists if the manifest is published or
the mock Batch marker is present. Native interrupted preparation keeps its
existing owned recovery checks.

## PR E Gemini Decisions

The [Gemini Decisions contract](gemini-decisions.md) adds manifest 11,
transport commitment 4, acknowledgment 5, evidence receipt 5 and physical
provenance 4 to V4 preparation. Provenance distinguishes measured body bytes,
unverified context fit, acknowledged refusals and definitive HTTP rejections.
Canonical results retain the existing schema. New OpenAI default precision
is tagged on its production context and physical commitment.

For a well-formed Gemini Choice with omitted or null confidence, the existing
question companion can retain `answer.choice_evidence` with the provider's
winner mapped to the presented item, both supplied probabilities in presentation
order and the missing-confidence state. The result remains `invalid` and the
canonical result and R analysis fields retain their existing missing values.

## PR D TypeSafe Decisions addition

The [Jev contract](typesafe-decisions.md) adds a separately dispatched V4
transport. Frozen limits record both unverified context checks. Rejection
evidence binds a safe reason, response hash and byte count to the physical
attempt. Run/status/resume diagnostics derive from that persisted reason.
Physical provenance version 3 retains the rejection, while the question
crosswalk preserves its member outcomes.

## PR C production Decisions addition

[Native OpenAI Decisions](openai-decisions.md) now uses the ordinary V4 installed
Python/CLI lifecycle with official SDK 3.42.1 and offline synthetic acceptance.
Production acceptance, privacy-filtered replay and physical provenance have
additive versions; historical synthetic contracts remain exact. Normalized/R
schema 1, SQLite3 and the existing R assertions remain unchanged. Live
qualification, Jev/Gemini integration and release remain deferred.

<a id="grouped-decisions-result-handoff-v1"></a>

## Decisions result handoff v1

The handoff is a canonical JSON object stored as an immutable content object
under the original run directory. The digest in the trusted publication reply
is the SHA-256 of the exact receipt bytes. Save it with the original run ID and
store. The receipt commits to the store generation and source manifest seal,
Decisions provenance bundle ID and manifest bytes. Version 1 records the
result high-water mark directly and binds the usage and event marks through
the provenance manifest.

Explicit independent scoring uses the same receipt and file schemas as grouped
scoring. Its original sealed transport index has one physical request per
logical question. Publication verifies the bound store identity and joins usage
to each original physical request at the settled cut.

The `results` descriptor and `result_rows` identify the registered canonical
rubric JSONL export at that result cut. `provenance_manifest` identifies the
existing Decisions V2 manifest with the descriptors for `questions.jsonl`
(rows V1) and `physical.jsonl` (rows V2).
Descriptor paths are relative to the original run directory and carry an
exact SHA-256 and byte length. Resolve them from the run directory that
contains the receipt's `objects` tree. File schemas and order stay unchanged.
The receipt is capped at 16 KiB, manifest metadata at 1 MiB per file, and
each handed-off JSONL file at 16 MiB. These caps apply to the handoff; existing
standalone export sizes and execution limits retain their own contracts.

Open requires the digest saved from publication and the original store
generation. It verifies the sealed manifest and the exact retained regular
files by digest and length, with bounded reads. It attests to the saved cut.
Consumers must verify the receipt and the same file bytes they parse.
[CLI commands](cli-spec.md#grouped-decisions-result-handoff)

## Comparative Decisions result handoff v2

Version 2 uses the same content-addressed receipt and original store generation
binding as version 1. It binds the run ID and executable manifest seal to the
exact V5 `provenance_manifest` descriptor, `bundle_id`, and result, usage and
event high-water marks. The V5 manifest in turn commits to all five companion
descriptors, including the complete `occurrences.jsonl` schedule. The `results`
descriptor and `result_rows` identify canonical all-attempt JSONL at the
same result mark. A zero result mark has zero rows and an empty JSONL file.

Publication checks the canonical results against the named question result links,
including unsuccessful outcomes and the distinct physical identities of retries.
Before issuing a fresh receipt from a cached bundle, publication compares its
companions with the sealed occurrence schedule and the selected result, usage
and event snapshot. It checks retained publication files and the receipt and
evidence files used to rebuild the snapshot for regular-file type and byte
bounds before reading them.
Usage stays on the physical companion. Canonical probabilities and
provider-supplied confidence retain their existing meanings and values.
Reopen verifies the original store generation, executable seal, receipt,
V5 reference and manifest, five companions, and canonical results by exact byte
identity. It verifies the result links within the saved cut after run advancement,
without reading SQLite. The existing 16 KiB receipt and 1 MiB per metadata file
limits apply. Each companion and the canonical JSONL file is capped at 16 MiB for
the handoff. Resolve descriptors relative to the directory three levels up
from `artifacts.handoff` and verify the same bytes the consumer parses.

For bound V10 `typesafe/systemone` `jev-1.14.0` Choice, the same V2 receipt
identifies a settled cut with V5 provenance and physical rows V3.
Both publication paths require the original run to reach a terminal state with
zero unresolved submissions. For a separate grouped cut, the publisher verifies
settlement and the bound preparation identity before staging, using the same
registry snapshot as the cut.
Each occurrence has exactly one original named question and terminal canonical
result linked to its physical attempt. Several grouped questions can share
an attempt and its single usage row. Publication checks the ordered initial commitments
and their response or definitive rejection links. Reopen also verifies the
saved preparation identity, occurrence, result and physical usage links.
A supplied numeric confidence of zero passes the confidence check and
is retained as zero on an otherwise valid result. Omitted or null confidence
leaves the canonical result `invalid` with `invalid_output` and null winner,
probabilities and confidence. For an otherwise valid response, the question
row's `answer.choice_evidence` records the supplied winner, presentation-ordered
probabilities and whether confidence was omitted or null. Usage remains on the
physical row even when the answer is invalid.

For a separate grouped comparative publication, that directory is the explicit
destination. It holds the same V2 receipt and V5 files, canonical results and
the sealed executable manifest object. Publication also retains the V5 named
reference there. It binds the original run, store generation and registered seal,
and projects the original schedule, provenance and canonical results from one
SQLite read transaction, including committed WAL frames. Separate publication
uses the same V5 provenance projection as in-store publication. Before staging,
it checks committed forwarding receipts for unresolved submissions in that
snapshot. It refuses when a receipt cannot be verified, falls beyond the
publication event mark, or belongs to a submission whose state excludes it
from in-store V5 provenance. An unregistered file cannot establish forwarding.
The selected run's existing lock fences execution while publication checks
retained artifacts.
External maintenance of the selected run and changes to source paths are
excluded by the quiescence attestation. The private staging
directory contains only derived files for the selected run. The published
directory includes a `handoff.json` reference to the same V2 receipt bytes for
recovery if the reply is lost. The seal and derived files may include source
paths and assessment metadata. Reopen verifies the original store generation,
retained seal and named cut without querying a registry.
[CLI commands](cli-spec.md#grouped-decisions-result-handoff)

## Gemini Decisions rubric result handoff v3

Version 3 uses the same receipt fields as version 2 and requires a positive
result mark and row count. It binds the original bound V11 rubric seal and
Decisions provenance V4 at the exact result, usage and event high-water marks.
The four companion descriptors use question rows V1 and Gemini physical rows
V4. Publication verifies the sealed transport index, named result links, and
once-per-physical usage through the existing provenance exporter. It rebuilds
any cached companion snapshot before issuing a pin. The handoff covers
original attempts with resolved responses or verified definitive transport
rejections and complete terminal result coverage. A rejection links the
original invocation to its committed `errored` results. Its observation and
answer fields remain null. Terminal invalid rubric results retain their
original identities.

The canonical result keeps the provider's expected index, code-weighted
expected score, modal category, supplied confidence and full labeled
probabilities in their existing fields. Unknown accounting fields stay null.
Open verifies the saved receipt, original store generation and preparation
identity, retained seal, V4 provenance and all four companions, and canonical
result links. The existing 16 KiB receipt, 1 MiB metadata and 16 MiB per
companion or result artifact limits apply. Consumers verify the exact bytes
they parse. [CLI commands](cli-spec.md#grouped-decisions-result-handoff)

## TypeSafe Jev rubric result handoff v4

Version 4 has the settled rubric receipt fields and bounds of version 3. Its
source seal is a bound V10 `typesafe/systemone` rubric run for `jev-1.14.0`.
The provenance descriptor requires manifest V3, question rows V1 and physical
rows V3. Publication verifies all original ordered question and physical
members, ties the result vector to the recorded response, and binds the
result, usage and event high-water marks. An accepted response may have
unsuccessful members. A definitive transport rejection links to the original
submission and its committed `errored` rows with a null observation and
named answer. An unresolved send or missing original result prevents
publication.

Canonical `provider_expected_index` retains the native Score `score`.
`expected_value` uses the rubric's numeric codes and the reported
probabilities. The modal label and its numeric value retain their separate
fields. Provider-supplied `confidence` is preserved independently in its
own field. Physical V3 keeps usage once per invocation and leaves unavailable
counters and cost null. Open verifies the saved digest, store generation,
seal, companions and result links without opening SQLite. The existing
16 KiB receipt, 1 MiB metadata and 16 MiB companion or result limits apply.
[CLI commands](cli-spec.md#grouped-decisions-result-handoff)

## Implemented PR B boundary

`RunSpecV4` now admits the strict immutable `RequestGroupingSpecV1` single/auto
union and explicit pair-presentation sources. Omission selects single; supplied
objects require mode. The ordinary Python/CLI lifecycle prepares and executes
V4 through the synthetic adapter only. New request/crosswalk/acceptance and
provenance versions are described in [the PR B contract](decisions-lifecycle.md).
Normalized results and CLI envelope remain version 1, and V1–V3 behavior/bytes
remain unchanged. The PR A paragraphs below are historical design context;
D1–D4 were accepted with PR #62's merge, and B execution was independently approved.

V4 `prompt.output_instructions` is optional plain, nonblank UTF-8 text, retained
verbatim and omitted from serialization when absent/null. New question renderer
revision 2 freezes the [task defaults or exact replacement](decisions-lifecycle.md);
revision 1 remains readable with its original defaults. The override never
changes protected assessment content or the typed no-tie/no-explanation contract.


**RunSpec versions 1/2 remain historical; explicit version 3 supports independently dispatched synthetic and production transport boundaries. Document and normalized-result schemas remain version 1.** Assessment models live in
`judgmentllm.models`, run configuration in `judgmentllm.config`, and normalized
outputs in `judgmentllm.results`. Public lifecycle services execute synthetic
assessments through the mock provider; explicit V3 also selects the Phase5A OpenAI production boundary. Other provider integrations remain later milestones. The internal
[persistence foundation](persistence-contracts.md) is implemented separately.
Subphase 6 scale tooling uses these same contracts without adding public result
fields or changing schema version 1. Benchmark reports are development evidence,
separate from canonical assessment exports. Milestone 3 Phase 1 adds a separate
standalone assessment-output contract boundary described below; document and
normalized-result schemas remain version 1.

## Issue #61 PR A: proposed native grouping contracts

The [native Decisions design](native-decisions-design.md) is the proposed M4
extension for OpenAI Decisions, Jev and Gemini Decisions. PR A changes no runtime
schema or public import: `execution.request_grouping` is **not accepted today**.
The strict frozen `RequestGroupingSpecV1` proposal has `single` (maximum 1) and
`auto` (required positive strict integer maximum) branches, explicit integer
version 1, forbidden unknown fields and deep boundary revalidation. Recommend a
new explicit RunSpec boundary rather than broadening V1–V3 grouping semantics;
this choice requires independent review before PR B.

The proposed native contract binds ordered logical task -> physical request ->
named question -> answer membership, question-specific scales/examples, exact
shared-input/question/body commitments, explicit CJ presentation membership and
retry ancestry. It preserves separately addressable results, complete probability
and coding maps, raw expected indices, selected versus modal labels, confidence
and original/presented CJ orientation. Physical usage/cost is recorded once and
joined through a versioned crosswalk companion, not copied per result.

PR B owns executable configuration/crosswalk/acknowledgment versions and genuine
old-store compatibility tests; C–E own independent endpoint wire contracts.
Existing result/JSONL/CSV/R schema 1 and CLI envelope 1 remain unchanged in A.
Absent new evidence means historical behavior/unavailable data, never fabricated
grouping proof or implicit migration. See the
[version plan](native-decisions-design.md#7-version-and-compatibility-plan).

The proposed [pair presentation input](native-decisions-design.md#pair-presentation-identity)
owns repetition/reversal expansion and seeded orientation once, before projecting
criterion-specific tasks. Its explicit versioned source membership retains each
member's original source `pair_uid`; the crosswalk keeps each projected task's
`source_pair_uid` alongside the shared `source_presentation_id`. The worked SCHED1
case defines three criteria, two repetitions and
reversals with one common schedule. Existing V1–V3 inputs and `prepare_pairs()`
remain independent; their criterion-specific schedules cannot be combined or
overwritten to manufacture compatible grouped members.

## Explicit RunSpec v2

`RunSpec` remains the public version-1 model. `RunSpecV2` opts into the new
renderer and output contracts; `load_run_spec()` dispatches strictly on an integer
root `schema_version`, defaulting omission to 1. Version 2 is never inferred from
a preset. V1 rejects v2-only prompt fields. The shared `VersionedModel` still
accepts only 1 for rubric, exemplar, criteria, response and result documents.

V2 retains existing input, grouping, explanation, generation, capture and template
controls. `prompt.output_order` defaults to `together`; `scores_first` and
`explanations_first` require rubric explanations. Pairwise permits only
`together`. `prompt.structured_output` defaults to `auto` and accepts `text` or
`native`. The mock selects text for auto and records native unavailability;
explicit native fails preflight. Strict capability rules remain enforced.
Unknown settings, arbitrary provider JSON/schema and reserved reasoning controls
are rejected. Existing generation controls retain sparse serialization.

Each v2 request has an exact `contract_version=2` contract for selected ordered
traits/categories or the presented pair and tie policy. Its immutable commitment
includes renderer version, requested layout/policy, resolved schema presentation,
ordered schema bytes/digest, requested property orders, prompt/payload digests
and source/dependency identities. Resume verifies these original commitments.
V2 wire layouts normalize to existing version-1 results and exports.

## Validation and serialization

Models reject unknown fields, implicit scalar conversions, booleans in numeric
fields, and nonfinite numbers, including numbers nested in metadata. Metadata
is an opaque JSON object. IDs are nonempty strings with no surrounding whitespace
or ASCII control characters; IDs and text are never silently trimmed.

Referenced input documents, response/exemplar/pair records, and normalized results
include `schema_version: 1`. Omission defaults to version 1; an explicitly supplied
version must be the integer `1`, excluding `true`, `1.0`, and `"1"`. Nested models
such as traits and levels belong to their containing document's schema version.

Assessment models remain mutable for Python use; generation settings and capability evidence are frozen. Library writers reconstruct a fresh deep snapshot immediately before serializing each record, including nested lists/models and unknown fields injected by `model_copy(update=...)`. Invalid current data or data that validators would repair is rejected; no cached instance validation is trusted. This invariant covers normalized JSONL, lossless CSV, derived R CSV, and the generic `write_jsonl` typed-record writer. Direct Pydantic serializer calls remain low-level operations and do not provide this export safeguard.

Use `model_dump(mode="json")` for JSON-compatible values and `model_dump_json()`
for JSON text. Default fields and nulls are included, except that absent generation
configuration and its unset members are omitted as described below. Lists retain source order.
`model_validate()` and `model_validate_json()` validate loaded records, including
score consistency. Original label scalars are preserved in `Level.source_label`;
`Level.label` is the canonical string used by scores and probability records.

## Original scoring receipt v1

The opt-in `run --json --scoring-receipt` view uses the eight version-1
control-envelope fields with `command` fixed to `run` and `artifacts` fixed to
`{}`. All fields are required. The original `run_id` is nullable and, when
present, is the locally generated lowercase UUIDv4 hex string. `run_status`
and `status` use the existing state and command outcome enums. `error` is null
on success. Otherwise it contains the existing error `category`, boolean
`retryable`, and the fixed `message` `Scoring command did not complete. Inspect the original store.`

`data` is a closed object with integer `schema_version: 1`, `mode` (`live`,
`bulk_live`, or null), `task_kind` (`rubric`, `pairwise`, or null), and
`counts`. A completed processing call includes the scope and a closed counts
object with `planned_tasks`, `completed_tasks`, `failed_tasks`,
`cancelled_tasks`, `blocked_tasks`, `pending_tasks`, `attempts`,
`successful_results`, `unsuccessful_results`, and `unresolved_submissions`.
Counts are nonnegative integers through 2^53−1. `planned_tasks` and
`pending_tasks` are both null when the plan is unknown. With a known plan,
`pending_tasks` equals the plan minus completed, failed and cancelled tasks,
and includes blocked and unmaterialized tasks. Completed and failed task
counts are bounded by their corresponding historical result counts. Each
result belongs to a distinct task and attempt combination. Grouping can produce
several results per attempt, and retries can produce several results per task.
Each unresolved live submission belongs to a distinct attempt. Local
cancellation can leave a task without a result. An `ok` receipt has no current
failed, cancelled or blocked tasks. Completion describes materialized work,
so the pending count follows the plan calculation even when work was filtered.

When the original call fails without a valid summary, `task_kind`, `counts`,
and `run_status` are null. `mode` is available once execution has selected it
from the validated configuration. Inconsistent counts produce exit 1 with
category `internal` and retain the verified original run ID.

The receipt carries local identity and typed processing state. Provider/model
strings, paths, provider rejections, usage, and arbitrary metadata are outside
this view. The caller already owns the store path and submitted configuration.
See the [CLI receipt view and exit codes](cli-spec.md#original-scoring-receipt).

## Assessment inputs

| Model | Fields and rules |
|---|---|
| `ResponseItem` | Required `item_id`, `text`; optional `metadata={}`. The model can represent empty text. Readers reject it unless `InputSpec.allow_empty_text` or the reader's keyword override permits it. |
| `Level` | Required `label`; optional `description=""`, `numeric_value=null`, `source_label` inferred from the supplied label. Labels accept strings or finite numeric scalars, excluding booleans, objects, and blank strings. An explicit source label must represent the same canonical label. |
| `Trait` | Required `trait_id`, `name`, `description`, and ordered `levels` of length at least two. Category labels must be unique after canonicalization. |
| `Rubric` | Required `rubric_id`, `name`, and nonempty `traits`; optional shared `description=""`. Trait IDs must be unique. Each trait has its own scale and coding. |
| `Exemplar` | Required `exemplar_id`, `text`; optional `scores={}` (trait ID to category label), `rationales={}` (trait ID to text), `metadata={}`. Scores and rationales are independently optional. |
| `PairwiseCriterion` | Required `trait_id`, `name`, `description`. Comparison criteria have no ordinal levels. |

`validate_exemplars(exemplars, rubric=None, criteria=())` rejects duplicate
exemplar/criterion IDs, unknown annotated traits, and unknown rubric categories.
Pairwise exemplars can contain text and criterion-specific rationales; ordinal
score annotations require a rubric and are rejected for pairwise criteria.
Selected exemplar order remains unchanged. There is no schema limit on stored
traits or exemplars and no automatic exemplar selection, omission, or truncation.

### Ordinal numeric coding

`Trait.coding_kind` identifies the rule as `explicit`, `numeric`, or `indices`.
`Trait.numeric_values` returns codes in category order, and
`Trait.resolved_levels` returns ordered `{label, numeric_value}` models.

1. If explicit `numeric_value` is used, supply it for every level. These values
   override default label coding and must be finite, distinct, and strictly
   increasing in rubric order.
2. Otherwise, wholly numeric labels use their numeric values. Nonfinite,
   duplicate numeric values (including `"1"` and `"1.0"`), and decreasing values
   are errors; they do not silently become index codes.
3. Textual and mixed numeric/text scales use `0, 1, ..., K-1`. A mixed scale warns
   if a numeric label differs from its assigned index; preflight also reports
   that warning structurally. For example, `[5, "Advanced"]` receives `[0, 1]`.

Explicit mappings may be nonuniform, for example `[1, 2, 7]`. Category labels
remain categorical; this contract introduces no continuous scoring scale.

### Pair occurrences

`PairTask` requires `pair_id`, `pair_uid`, `left_item_id`, `right_item_id`, and
`trait_id`. The two item IDs must differ. Text is referenced through response
IDs; inline pair texts are not part of version 1.

`original_order` defaults to `[left_item_id, right_item_id]` and must equal that
order if supplied. `presented_order` defaults to the same order and must be a
permutation of the two IDs. Optional fields are `source_pair_uid=null`,
`repetition_index=0`, `is_reversal=false`, `reversal_group=null`, and `metadata={}`.
The repetition index is a nonnegative integer.

`pair_id` identifies the underlying pair; `pair_uid` identifies one scheduled
occurrence. Repetitions and reversal audit occurrences have distinct `pair_uid`
values. The preparation helper preserves the base occurrence as `source_pair_uid`.
Seeded presentation changes order, not occurrence identity. Reversal presentations
are opposite their corresponding base presentation.

## Standalone assessment-output contracts (Milestone 3 Phase 1)

`judgmentllm.output_contracts` defines strict `RubricOutputContract` and
`PairwiseOutputContract` models. Their literal integer `contract_version=2`
identifies output interpretation semantics only. It is neither a RunSpec version
nor a permitted model-output field: closed output validators reject it. The existing shared `VersionedModel`
continues to accept document `schema_version=1` only.

Rubric contracts contain a nonempty, unique ordered tuple of validated `traits`,
`task_kind="rubric"`, `output_order="together"` and `explanations=false` by default.
`scores_first` and `explanations_first` require explanations; each uses separate
`scores` and `explanations` arrays, joined exclusively by exact trait ID. Pairwise
contracts contain the exact `pair`, `task_kind="pairwise"`, `allow_ties=false`,
`explanations=false`, and only the default `output_order="together"`. Tie policy
is not a rubric setting. Unknown or incompatible fields are errors.

`generate_output_schema` produces closed JSON Schema 2020-12 objects from that
validated membership. Scores use disjoint exact-trait alternatives and each
trait's ordered category enum. Arrays have exact membership-count bounds;
local validation additionally enforces complete unique membership. Required
explanations must be nonblank locally. The schema requests meaningful property
order, and `serialize_output_schema` preserves that order in UTF-8 JSON bytes.
Historical canonical semantic hashes continue sorting keys; they are distinct
from ordered provider-facing serialization. No user-authored schema is accepted.

The strict contract validators accept raw JSON text/bytes or parsed data and
return existing `CategoricalOutput`/`PairwiseOutput` selections. Raw bytes must be strict UTF-8. Raw decoding rejects duplicate object keys,
malformed JSON and nonfinite numeric tokens. Parsed data is recursively checked
for finite JSON values, rejecting nonstring object keys and arbitrary Python
objects. Duplicate-key detection must occur before SDK decoding: a parsed dictionary
cannot reveal discarded duplicate keys and carries no such guarantee. Complete
rubric validation rejects every missing, duplicate, unknown or malformed member;
it never reports partial salvage as a valid whole output. Explanation fields,
including explicit nulls, are forbidden when disabled; separated scores forbid
inline explanations. IDs/category labels match exactly without coercion or repair.

The new pairwise schema requests only `winner_id` for forced choice, plus a
required nonblank explanation when enabled. Its compatibility validator also
accepts the closed historical `tie:false` form and normalizes an omitted tie to
false. With ties enabled, explicit `tie` is required and must agree with a null
winner for a tie or a presented winner ID for a non-tie. Neither probabilities
nor missing output imply an observed winner. The historical v1 parser still
requires its explicit `tie` field.

The optional explicit contract on internal `execution.processing.interpret`
allows independent-member salvage from recognizable envelopes. It indexes
scores/explanations separately, invalidates a trait duplicated on either side,
and preserves complete siblings through existing normalizers. Unexpected entries
produce bounded content-free counts. An unrecognizable envelope completes no
members. Contract task kind, exact ordered membership, trait definitions and
explanation/tie settings must match the supplied request/specification. All task/request/attempt IDs, statuses, mapped codes,
probabilities and original/presented orientations use existing result semantics.
Generative categorical selection without probabilities remains `category_code`,
with no fabricated expected score, probability distribution or modal category.

Phase 2 binds this contract-aware boundary to explicit RunSpec v2, shared
rendering/preview and immutable schema/request commitments before mock
submission. V1 retains its original behavior. Real provider adapters/translation
remain later deliverables. Phase 4B now persists safe usage/reasoning/order evidence through separate companion receipts.

## Run configuration

`load_run_spec(path) -> RunSpec | RunSpecV2` loads safe YAML/JSON, rejects duplicate keys,
and resolves references against their containing configuration file.
`load_rubric(path) -> Rubric` loads an individual rubric. Direct Pydantic model
validation never opens files.

| Field | Version 1 behavior |
|---|---|
| `task_kind` | Required `rubric` or `pairwise`. |
| `input` | Required response `InputSpec`, or a path shorthand. `InputSpec` has `path`, optional `format: csv/jsonl` inferred from extension, and `allow_empty_text=false`. |
| `rubric` | Required for rubric tasks; inline rubric or referenced YAML/JSON. |
| `criteria`, `pairs` | Required nonempty criteria and pair input for pairwise tasks; incompatible with rubric tasks. Criteria can be inline or a referenced `{schema_version, criteria}` document. |
| `exemplars` | Ordered inline list or referenced `{schema_version, exemplars}` document; defaults to empty. |
| `provider`, `endpoint`, `model` | Required nonempty strings. Model IDs remain open; these values do not imply an implemented or qualified provider adapter. |
| `generation` | Optional strict `GenerationSpec` with `temperature`, `top_p`, and `max_output_tokens`; omitted/null/empty means no requested controls. Only non-null requested members serialize. No provider defaults are inferred. |
| `execution` | `mode=live` (`live/bulk_live/batch_native` intent), `grouping=independent` (`independent/grouped/auto`), optional fixed `groups`, optional positive `max_traits_per_request`, `explanations=false`, optional `tier`, `concurrency=4`. New-run `cache_policy` defaults to `off` for both tasks. Explicit markers require the scoped offline candidate. `auto` is historical-only. [Versioned cache policy](prompt-caching.md) |
| `prompt` | Choose `preset` or `file`; `advanced=false`; configurable rendering safeguards under `limits`. Default preset follows task kind and explanation setting. Advanced mode requires a custom file. |
| `normalization` | `NormalizationOptions`, with `probability_sum_tolerance=1e-8`, configurable in `[0,1)`. |
| `capture`, `output_path` | `capture=full` (`full/minimal`); output defaults to `run-data` relative to the run configuration. Internal preparation enforces source retention policy; its runtime store is supplied separately and must be local. |
| `seed`, `strict_capabilities`, `allow_ties` | Optional integer pairing/presentation seed, distinct from a future generation seed; strict capabilities defaults false; ties default false and are pairwise-only. Tie prompts require a custom template. |

Implemented V1–V3 pairwise preparation uses independent grouping. Fixed groups must partition all
rubric traits exactly once without empty groups. Auto grouping requires an
explicit or supplied capability limit; it never invents context windows or
splits exemplars. Retry policy is an execution-service control; it is not a RunSpec field. Explicit
retry selection uses the public resume interface. RunSpec V2 (exact synthetic
route), V3 (production generative routes) and V4 (Decisions) admit
`execution.mode: bulk_live`. In bulk mode, optional
`execution.bulk_limits.requests_per_minute` and `tokens_per_minute` are strict
positive integers. Absent fields are omitted. Production TPM requires a
verified input, output and reasoning bound and is currently unsupported.
Synthetic fixtures count UTF-8 bytes of the exact input and deterministic
response as synthetic units. Native batch uses separate typed invocation bounds
and separate V2 mock/V3 OpenAI generative consumers. OpenAI collection admits
screened sources up to 8 MiB with pinned byte size and actual EOF. Live spending
authorization and account-specific qualification remain separate later gates. [Native-batch versions and evidence](native-batch.md)

### Generation configuration and extensibility

`GenerationSpec` accepts these optional controls; every value defaults to unset:

| Field | Neutral schema rule |
|---|---|
| `temperature` | Finite nonnegative number; no universal upper limit is invented. |
| `top_p` | Finite number in `[0, 1]`. |
| `max_output_tokens` | Strict positive integer; a fractional number, numeric string, or boolean is invalid. |

Numeric controls reject booleans, numeric strings and nonfinite values. Neutral
sampling values preserve integer versus float representation. Schema validity
does not establish provider support. Endpoint/model restrictions
may narrow the accepted range or prohibit combinations such as requesting both
sampling controls; there is no universal prohibition of that combination.

For example, the following block requests two values and leaves `top_p` unspecified:

```yaml
generation:
  temperature: 0
  max_output_tokens: 512
```

Omission, `generation: null`, `{}`, and all-null members normalize to no
generation configuration. With no controls, `RunSpec.model_dump()` and
`model_dump_json()` omit `generation`, preserving Milestone 1 serialization.
Nonempty generation serialization omits null members and retains explicit zero
values. Execution settings and the top-level `seed` do not populate generation.

The extensibility design reserves typed generation fields `top_k`,
`stop_sequences` (ordered strings), `repetition_penalty`, `frequency_penalty`,
`presence_penalty`, and `generation.seed`, plus adapter-owned typed reasoning/
thinking controls. These are not accepted fields in this initial foundation.
Future additions require documented strict schemas and per-adapter validation;
provider-specific extensions must be owned by their adapters. There is no
dictionary for arbitrary provider request JSON. Future stop sequences retain
their exact text and ordering and must obey the capture policy for text-bearing
configuration. A generation seed cannot guarantee identical provider outputs.

### Generation capability and reproducibility boundary

`CapabilityProfile.generation` optionally supplies `GenerationCapabilities` for
an exact `provider`, `endpoint`, and `model`. Each current parameter has a
`GenerationParameterCapability` with `supported` (`true`, `false`, or null for
unknown) and optional `minimum`/`maximum` bounds. Typed
`incompatible_combinations` name controls that cannot be requested together.
Evidence fields (`source`, `fixture_tested`, `live_qualified`) are separate from
the requested settings; neither a schema-valid run nor synthetic evidence
establishes cloud qualification. The foundation embeds no cloud support matrix.

Known unsupported settings, violated bounds, incompatible combinations and
mis-scoped evidence fail preflight. Required unknown support is reported
explicitly and becomes an error under `strict_capabilities`. Runs without
generation controls receive no new generation diagnostics and preserve existing
strict-capability behavior. Unknown model IDs remain valid configuration values.

All explicitly requested controls contribute to a separate generation commitment
for immutable manifests and reproducibility. Item, pair and task IDs stay stable.
Request context incorporates generation only when controls are explicitly
requested; configurations with no generation controls retain their Milestone 1
request IDs. Structural IDs are not exact payload identities.
Capability evidence can change without changing requested settings
identity. Before submission or resume, revalidate against the latest available
restrictions; newly known incompatibilities block continuation. A changed
requested control cannot reuse the frozen configuration or submission identity.

Generation-only commitment fixtures remain distinct from complete executable
manifests. Internal preparation now freezes source identities and indexes,
seals the complete manifest, and combines source and generation verification.
Source provenance retains exact original hashes separately from normalized
semantic configuration identity. Minimal capture commits text-bearing assessment
configuration through hashes and source references. Mock request preparation
includes each requested setting in the actual prepared body and its exact byte
hash, preserving omission and values. Real adapter mappings remain deferred. Milestone
3 implements generative mappings, Milestone 4 rejects inapplicable settings on
native score/decision endpoints, and Milestone 5 verifies live/batch parity.
Public CLI configuration and the Milestone 6 `rubricLLM` wrapper use this same
RunSpec rather than inventing independent defaults or provider payload schemas.

## Normalized results

Both `RubricResult` and `PairwiseResult` require separate `run_id`, `task_id`,
`request_uid`, and `attempt_id`. Logical task IDs remain independent of grouping;
request IDs identify ordered groups and assessment context. The mock executor
allocates distinct durable attempt IDs and stores observed outcomes without changing this normalized result schema.

Common fields include `status` (`complete/invalid/refused/errored/cancelled`),
`error_kind`, `error_message`, `provider`, `endpoint`, `model`, `tier`, `mode`,
`confidence`, `explanation`, optional usage counts (`input_tokens`, `output_tokens`,
`cache_read_tokens`, `cache_write_tokens`), and optional audit references
(`raw_response_path`, `prompt_path`, `manifest_sha256`). Unavailable values stay
null. Confidence is bounded to `[0,1]`; usage counts are nonnegative integers.
The effective `probability_sum_tolerance` is recorded when probabilities exist.
Mock submission/observation identities, immutable manifests and sidecars are
linked through repository evidence. Real provider request/batch IDs and SDK
diagnostics remain assigned to their adapter milestones.

### Rubric results

`normalize_rubric_result(trait, *, run_id, task_id, request_uid, attempt_id,
item_id, category_label=None, probabilities=None, provider_expected_index=None,
explanation=None, options=None, provider=None, endpoint=None, model=None)`
returns `RubricResult` with `task_kind="rubric"`, `trait_id`, and the complete
ordered `resolved_levels` coding.

| Field | Meaning |
|---|---|
| `category_label`, `numeric_category_value` | Observed provider-selected category and its code, if supplied. They are never inferred from probabilities. |
| `modal_category_label`, `modal_numeric_category_value` | Highest-probability category and code when a distribution exists. Tied maxima choose the first category in rubric order. |
| `probabilities` | Complete ordered array of `{level_label, probability}`; null for categorical scoring. |
| `expected_value` | `sum(probability * numeric_value)` over every category; null without a distribution. |
| `provider_expected_index` | Unmodified provider-reported zero-based expectation, if supplied; finite and within the category-index range. Never substituted for a mapped expectation. |
| `primary_score`, `primary_score_kind` | Expected value and `expected` when probabilities exist; selected code and `category_code` otherwise. Unsuccessful results cannot claim a primary score. |

Distributions must match every rubric label exactly once in rubric order. Each
probability must be finite in `[0,1]`, and the sum must differ from one by no more
than the configured absolute tolerance. Zero tolerance requests an exact sum.
No malformed array is silently reordered, filled, or renormalized. A selected
category can differ from the modal category; both observations are retained.
Direct result validation also rejects inconsistent codes, expectations, modes,
and primary scores.

For labels `Beginning, Developing, Proficient` with default codes `[0,1,2]`,
probabilities `[0.10,0.25,0.65]` yield `expected_value=1.55`. Explicit codes
`[1,2,7]` yield `5.15`, while the provider index remains `1.55` if reported.
A categorical `Proficient` yields only its code, without invented probabilities.

`validate_categorical_output(data, traits, *, explanations=False)` independently
validates generative JSON shaped as
`{"scores":[{"trait_id":"quality","category_label":"Proficient"}]}`.
It rejects missing, duplicate, and unrequested traits, unknown categories,
unknown fields, numeric category labels (generative labels must be strings), and
absent/blank explanations when required. If explanations are not requested, the
`explanation` field is forbidden, including an explicitly supplied null. Prompt
edits cannot disable this validation.

### Pairwise results

`normalize_pairwise_result(pair, *, run_id, task_id, request_uid, attempt_id,
winner_id=None, tie=False, p_left=None, p_right=None, p_tie=None,
allow_ties=False, explanation=None, options=None, provider=None, endpoint=None,
model=None)` returns `PairwiseResult` with `task_kind="pairwise"` and the pair's
original/presented order and occurrence/reversal metadata.

A complete result requires a winner among the original two IDs or an explicitly
permitted tie. A tie has `winner_id=null`; forced choice rejects ties. Optional
probabilities must contain both `p_left` and `p_right`; when ties are permitted,
`p_tie` is also required for a complete distribution. Probabilities always refer
to original left/right IDs, regardless of presentation, and use the same sum
validation as rubric distributions. Winners are observed, never inferred from
probabilities. `presented_first` and `presented_second` are convenience Python
properties; serialized records retain `presented_order`.

`validate_pairwise_output(data, pair, *, allow_ties=False, explanations=False)`
validates `PairwiseOutput` separately from normalization. Its shape is
`{"winner_id":"A","tie":false}`; a permitted tie uses
`winner_id=null` and `tie=true`. Both `winner_id` and `tie` must be supplied.
Unknown fields, missing outcomes, invalid winners, forbidden ties, missing required
explanations, and an explanation field when explanations are not requested are errors.

## Streaming file formats

`judgmentllm.io` provides lazy `read_responses`, `read_pairs`, `read_jsonl`,
`read_results`, and `read_results_csv` readers. Response/pair readers retain only
seen IDs for duplicate detection plus the current record; they do not allocate
a response-by-trait Cartesian product. Late errors remain possible during
iteration. CSV requires named columns; metadata and pair order fields contain
JSON. Unknown/duplicate columns, malformed rows, duplicate IDs, and blank JSONL
records fail with a source location.

JSONL is the canonical normalized format. `write_results_jsonl` and generic
`write_jsonl` consume iterables one record at a time and return the count written.
`export_results_csv` uses a fixed union header for rubric/pairwise fields and
preserves nested coding/probability arrays as JSON cells. Null is the literal
`\N`; an empty string stays empty; string values beginning with a backslash gain
one escape backslash. `read_results_csv` reverses these rules and revalidates
models. The result kind's unused union columns must be null.

Writers overwrite their destination and require its parent directory to exist.
Failure can leave a partial file. These utilities are not a persistence journal.
Capture modes govern runtime persistence; offline preview returns full
requested text. Never put credentials in configuration, metadata, or examples.

## Derived R-compatible audit views

`export_pairwise_r_csv(path, records, *, na_string="NA")` and `export_rubric_r_csv(...)` are available from `judgmentllm` and `judgmentllm.r_exports`. These iterator-based views revalidate each current result and retain every supplied attempt, including failures and observed ties. They do not replace the canonical normalized formats. IDs must be imported as character strings in R. Missing values use a configurable marker with literal collisions rejected. See [the complete R export schemas and runnable examples](r-interoperability.md).

Pairwise `ID1/ID2` (`A_id/B_id` aliases) represent presented order. `better_id` preserves an observed winner; numeric `result` is 1/0/0.5 only for successful observed wins/ties. Original `p_left/p_right` and presented `p_first/p_second` remain distinct. Rubric views retain score kinds, selected/modal categories, expected values, and complete probability/coding JSON. Selecting an analysis dataset requires explicit attempt choices; exporters never select or combine retries.

## Internal mock execution evidence (Subphase 3)

Normalized results remain schema version 1 with unchanged canonical/R export
columns. Submission and observation IDs are linked through repository evidence,
not added as competing result columns. Real task/request/attempt identities and
existing provider/model/mode/manifest/audit-path fields are populated through
validated reconstruction. Synthetic distributions preserve selected categories,
modes, expectations, and complete mappings separately; pair probabilities remain
in original orientation despite reversed presentation.

The typed mock wire protocol is `judgmentllm-mock-v1`. It commits original ordered
membership, exact dependency, scope, prompt, output contract, and sparse requested
generation controls. Unspecified generation is omitted. Prompt hash, actual-byte
payload hash, logical request, attempt, correlation, and observation identities
have separate meanings. An independent accepted observation must exist before
retrieval/normalization; deterministic recipes and hashes alone cannot establish
acceptance. Local preparation failures and unresolved submissions create no
normalized judgments. Refusal, invalid received output, authoritative provider
error, and definite invoked transport nonacceptance retain distinct evidence.


## Provider evidence records (Milestone 3 Phase 4A)

`judgmentllm.evidence` supplies standalone strict, frozen public records with their
own `schema_version: 1`. Unknown fields, incompatible semantics and coercions are
rejected with fixed content-free validation diagnostics. Existing `ID` and
`SHA256` types preserve identity compatibility and character IDs with leading
zeros. These records are independent of RunSpec v1/v2, assessment results,
receipts, SQLite and CLI control schemas; none of those changes in Phase 4A.

| Record | Scope and contract |
|---|---|
| `EvidenceIdentity` | Existing run/request/attempt/submission IDs and nullable observation ID, supplied from trusted execution metadata. |
| `ProviderUsage` | Reported facts for one physical submission, including nullable observation/remote/failure references, scoped provider/model/SDK metadata, clock-qualified timing, six nullable strict nonnegative token counters, source/semantics version, typed breakdown and separate reported/estimated cost. |
| `ProviderObservationMetadata` | One established observation: requested rubric layout or null for pairwise, nullable safe emitted root/member key sequences, occurrence indices, known trait IDs, adherence/evidence enums and a safe unknown reason. |
| `ReasoningEvidence`, `ReasoningAuthorization` | Observation-level documented block kind, field/type, ordinal, availability and nullable safe artifact/hash references; explicit retention decisions independent of assessment explanations and computation requests. |
| `ScopedProviderEvidence`, `EvidenceProvenance` | Exact provider/endpoint/model or unresolved model scope, nullable SDK/API version, feature and provenance; separate implementation, fixture and live qualification facts. |

No extractor creates a client, reads credentials, writes artifacts, aggregates a
run or infers unreported counts/costs. `None` is unknown and differs from zero;
missing totals are never calculated. Typed usage breakdowns retain original
provider field paths and explicit inclusion/exclusion semantics. Detail counts
must not be added to parent counts. Repeated retrieval of an observation is not
another physical submission; distinct retries remain distinct submissions.

Order extraction accepts the existing `OutputCommitmentV2` and exact emitted text
with an explicit trustworthy source. It uses the existing duplicate-rejecting
JSON decoder after byte/depth bounds; member occurrences are bounded too.
Duplicate/malformed/truncated/oversized evidence produces safe unknown metadata.
Only contract-authorized key names and trait IDs already in the contract can
survive extraction; unsafe sequences become null and use `unsafe_key_names`.
Array occurrence indices do not claim trait order. A verified mismatch is
strictly diagnostic and never changes normalized validity or retry authority.

Full capture alone does not authorize reasoning retention. Minimal capture cannot
retain reasoning text. Explicit summary authorization covers documented summaries;
provider-text authorization covers documented thinking blocks. Phase 4A represents
these decisions without changing RunSpec or current execution capture.

Exact callable interfaces and limits are in the
[Python API](python-api.md#standalone-evidence-phase-4a-implemented). Durable
attachment, receipts/recovery, redaction and evidence revision persistence remain
Phase 4B; native translation/transport is 4C; real generative adapters Phase 5;
companion exports and new R joins Phase 6; explicit live qualification Phase 7.
Current canonical/R result schemas and all existing strict R gates remain intact.

## Offline credential status (Milestone 3 Phase 3)

`CredentialStatus` is a separate frozen diagnostic record, not run configuration
or assessment evidence. Its five fields and cross-field constraints are
documented in the [Python API](python-api.md#credential-diagnostics-phase-3-implemented).
The CLI uses the existing version-1 control envelope. No RunSpec v1/v2, result,
manifest, database or export schema changes accompany authentication diagnostics;
no credential values or status snapshots enter those contracts.

## Durable provider evidence (Phase 4B)

Normalized result schema 1, RunSpec v1/v2, mock wire v1/v2, canonical/R columns
and CLI envelope 1 are unchanged. New internal stores use registry schema 2;
historical schema 1 is verified without migration/backfill and has unavailable
companion evidence. Usage is once per physical submission, order/reasoning once
per observation, joined through existing attempt/request/submission identities.
No token counts or reasoning blocks are added to assessment rows.

Separate evidence receipts version 1 bind immutable execution identities, payload,
acknowledgment/response commitments and capture/authorization policy. Append-only
usage revisions have explicit source/version and stable sequence high-water
selection; corrections replace selection, never add charges. Safe order metadata
survives minimal capture. Reasoning retention defaults to none and filtering
precedes body retention; positive synthetic fixture grants are separately sealed.
See [persistence contracts](persistence-contracts.md#phase-4b-durable-evidence-integration).

Complete reported Anthropic 5-minute/1-hour cache-write subdivisions cannot sum
to more than their reported parent. Partial subdivisions and absent parents stay
valid unknown/partial facts; equality and missing totals are never manufactured.
`synthetic.reported_cost` cannot accompany a real-provider usage identity.


## Internal native-projection contracts (Phase 4C1)

Standalone internal version-1 projection and transport-decision records do not
change RunSpec v1/v2, normalized results, exports, schema-selection v2 or durable
output commitments. They retain exact ordered schema and format-fragment text,
byte hashes, immutable assessment identity/settings, scope/profile versions,
requested property orders and explicit native/local constraint records. The
semantic projection/decision digest is separate from ordered byte identity and
from existing request identities. Required identifiers/category labels exist in
memory but are not diagnostic or minimal-capture evidence.

The [OpenAI projection matrix](assessment-provider-evidence.md#phase-4c1-openai-projection-matrix)
documents the conservative subset and general schema limits. Every accepted
assessment still passes the complete existing canonical validators. No new
user-authored JSON-schema parameter, arbitrary payload setting, result column,
R export or persistence migration is introduced. Durable integration is 4C3.


Native-record `model_validate_json()` rejects duplicate object keys at every
JSON depth before Pydantic can apply last-key-wins decoding. A duplicate is
invalid even when its final occurrence matches the expected value and all
projection/decision digests would otherwise match. This applies to projection,
decision, native scope and private profile JSON entry points. Both passes consume the same immutable JSON: exact built-in `str`/`bytes`, or
one snapshot of built-in `bytearray`. Input subclasses are unsupported. JSON-mode
validation preserves date/tuple parsing, Unicode and exact version tokens. Errors are content-free. Historical `EvidenceModel` parsing and existing
serialized representations/identities remain unchanged.


## Internal native-projection V2 contracts (Phase 4C2)

The new standalone `NativeSchemaProjectionV2` and `TransportDecisionV2` contracts
coexist with unchanged OpenAI V1 records. Their evidence-envelope `schema_version`
remains 1, while `projection_version` and `decision_version` are independently 2.
No RunSpec, output contract, normalized result, persistence or R schema changes.

V2 retains detached source semantics, exact canonical schema identity, exact
ordered native/SDK-configuration/converted-format representations and hashes,
requested root/member orders, reviewed route/dialect/implementation scope,
constraint coverage and provenance. No universal schema-name field is imposed.
Coverage distinguishes representation, SDK retention, documented support and
independently verified enforcement; the last remains unknown for real models.
Every complete canonical local validator remains mandatory.

Strict JSON ingress inherits the Phase 4C1 immutable snapshot and duplicate-key
preflight, including nested and escaped-equivalent duplicates. Rehashed inconsistent
records fail regeneration checks. V2 identities use distinct versioned domains.
Frozen decisions bind the exact Google schema route and verify without reselection.
Content-bearing schema records are in-memory candidates, not minimal-capture
metadata or authorization for durable retention.


## Explicit RunSpec 3 and durable transport versions

`RunSpecV3` / `PromptSpecV3` are additive typed contracts. Root `schema_version: 3`
is required; omission still selects 1. V1/V2 reject the new field and keep exact
serialization. V3 inherits assessment controls and adds
`prompt.native_mechanism`, a closed literal union of nine reviewed mechanisms.
Auto/native require that explicit route; text may omit it. Unknown mechanisms,
arbitrary provider dictionaries and user-defined schemas are rejected.

`OutputCommitmentV3` commits the unchanged neutral contract 2, renderer 3,
FrozenTransportSelection 1, canonical schema bytes and semantic identity, optional
unchanged projection 1/2, exact SDK fragment, repetition policy and scoped runtime
context identity. Content-bearing fields remain private in representations.
`TransportPlanV1` commits configuration, input dependency, ordered membership,
output, prompt and physical identities before the complete payload is assembled.
`TransportCommitmentV1` adds exact schema/configuration/format/prompt/payload
hashes and lengths plus the final plan digest. Its safe receipt contains no
complete schema, category labels, student responses or exemplars.

These new records inherit duplicate-safe JSON ingress, strict integer version
tokens, frozen/deep-revalidated values and content-free errors. Semantic hashes,
ordered representations and final payload hashes are distinct. Unknown fields,
changed nested values and conflicting rehashed records cannot replace immutable
manifest/attempt bindings. Normalized results, outcome semantics, schema 1
exports and R contracts are unchanged. Production execution still has no real
generative adapters; native preparation uses private synthetic context only.


## Phase 5A production records

RunSpecV3 is required for OpenAI `responses` and `chat.completions`, even with
`prompt.structured_output: text`. Existing V1/V2 configurations never gain
production execution or migrate sealed runs. V3 is shared configuration syntax;
its transport context and sealed manifest distinguish synthetic from production.

Production manifest 4 identifies `openai-production-v1`; output commitment 4,
PreparedRequestV4, and transport commitment 2 have independent version tokens.
RenderedProductionPromptV1 carries output commitment 4 with renderer 3 text.
Historical RenderedPromptV3/output commitment 3 remain unchanged. Production
receipts bind original physical IDs, ordered membership, authority/context,
configuration and generation, exact prompt/schema/body hashes and lengths, SDK
scope, explicit storage=false, and retry lineage. API bodies contain no local
transport-plan or identity fields.

New Responses usage has source `openai.responses.usage`; cached input and
reasoning output counters are included in parent counters, never summed twice.
Optional observation metadata preserves reported model, SDK and completion outcome
separately from requested configuration. Absent metadata retains historical
serialization. Existing result/CSV/JSONL schemas and IDs are unchanged.


## Phase 5A assessment diagnostic record

`AssessmentDiagnosticV1` is an optional nested `assessment_diagnostic` in the
existing version-1 companion evidence receipt. Absence is omitted from serialized
receipts, preserving historical bytes. This addition changes neither RunSpec,
manifest, SQLite schema nor normalized result/JSONL/CSV/R columns.

The record independently versions its diagnostic as integer `1` and binds the
complete run/request/attempt/submission/observation identity, endpoint, requested
and reported models, remote response identity, provider outcome and capture
policy to safe extraction metadata, `parser_diagnostic` and `canonical_valid`.
The latter describes complete canonical output validation, independently of
provider acceptance and any per-member result salvage. Fixed parser diagnostic
codes
cover JSON syntax, duplicate keys, root/field/trait/category/winner errors,
missing text, unsupported/multiple components and size bounds. Provider outcomes
record refusal, truncation and completion independently. No arbitrary provider
values or excerpts enter metadata.

Only one separately recognized documented assessment-text component is eligible.
The 1 MiB component cap is independent of the unchanged 8 MiB HTTP response cap
and whole-envelope safety rules. An oversized diagnostic does not suppress an
existing independently proven-safe whole-envelope retention. Full capture
retains exact UTF-8 text even when local validation fails; minimal capture
stores a hash-only artifact and byte
length. Over-limit or unsupported extraction is withheld without truncation or
hashing unauthorized content. Reasoning, unknown fields, tools and provider
metadata are excluded. Protected text is unvalidated output, not a scoring input
replacement, retry grant or qualification claim. Historical omissions remain
unavailable. See the read-only [inspection service](python-api.md#read-only-assessment-diagnostics).


## Anthropic production additions (Phase 5B)

New Messages execution uses `ExecutableRunManifestV5`, `OutputCommitmentV5`,
`PreparedRequestV5` and `TransportCommitmentV3`, with distinct Anthropic digest
domains and explicit SDK/API/model/endpoint/physical identity. Request policy
records requested versus default4096 max tokens, tier and cache decisions without
rewriting `GenerationSpec`. Configuration remains RunSpecV3. The independent
`AnthropicProductionContext` never reinterprets an OpenAI production context.

Assessment component/diagnostic V2 adds Messages endpoint and safe stop-reason
metadata. Recognition, exact component hash/length and capture authorization stay
separate from validity; no text is serialized in inspection metadata. Existing
OpenAI diagnostics V1, manifests V1–V4, output commitments V1–V4, synthetic
transport receipt1, OpenAI receipt2, SQLite schema and normalized result/export
versions remain unchanged. Anthropic usage keeps total null and distinguishes
uncached input from cache creation/read subdivisions. No distributions are added.

The Anthropic qualification plan has its own provider namespace. Its exact source,
complete request bytes, per-case input estimate evidence and plan digest are
immutable; plan creation grants no physical submission authority. See the
[adapter guide](anthropic.md) for controls and estimate limitations.

## Gemini Developer production additions (Phase 5C)

Gemini Developer uses manifest 6 (`gemini-production-v1`), output commitment 6,
prepared request 6, transport commitment 4, and assessment component/diagnostic 3.
These are additive independent versions; RunSpec remains 3, SQLite remains 2,
neutral output remains 2, and normalized JSONL/CSV/R results remain 1. Historical
OpenAI, Anthropic and synthetic identities are unchanged and never migrate.

The exact scope is `gemini` / `models.generate_content`, google-genai 2.34.0,
v1beta. Request commitments retain one candidate, no SDK continuation/function
calling/retries, local timeout policy, sparse requested generation, exact prompt,
ordered membership and the two existing Google projections. Native SDK-config
and physical format fragments have distinct hashes. Actual intercepted SDK HTTP
bytes, including float conversion, JSON spaces and Unicode escaping, must match
the sealed complete body before forwarding. No key or local identity enters it.

Usage adds source `gemini.generate_content.usageMetadata` under existing evidence
semantics version 1. `promptTokenCount`, `candidatesTokenCount`, `thoughtsTokenCount`,
`cachedContentTokenCount` and `totalTokenCount` map to the existing nullable
counters. Thinking is excluded from candidate output; cached input is included
in prompt input. `toolUsePromptTokenCount`, when reported, is a breakdown included
in the reported total. Totals and prices are never derived from partial data.
Usage stays once per physical observation rather than once per rubric trait.

Diagnostic 3 records only closed finish/block reasons and component metadata.
Protected recognized assessment bytes are separate from reasoning, signatures,
canonical validity and whole-envelope retention. Missing historical diagnostics
remain missing. The offline qualification-plan version 1 has its own namespace,
requires a clean exact source and grants zero requests. The separate executor
authorization and later [live acceptance](gemini-live-qualification-acceptance.md)
do not rewrite that plan or change these contracts.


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
production native registry were preserved. The later live acceptance changes one
reviewed profile, preserving all schemas and historical source/authority identities;
affected historical reconstruction requires its original source checkout.


## Vertex production additions (Phase 5D1)

Vertex uses independent manifest 7 (`vertex-production-v1`), output/prepared
request 7, transport commitment 5 and assessment component/diagnostic 4.
RunSpec3, SQLite2, canonical assessment2 and normalized JSONL/CSV/R1 remain
unchanged. New scope `vertex.generate_content.usageMetadata` preserves nullable
prompt/candidate/thinking/cache/total counters; no totals or prices are inferred.
Reasoning field identity is independently `vertex.generate_content.thought`.
Complete mode/project/location routing is hash-bound to source/context and each
physical request. No project/credential string enters status or retained route
metadata. Original transport versions and Google projections are unchanged.

Authentication policy2 adds only explicitly selected Vertex key mode, source
`JUDGMENTLLM_VERTEX_API_KEY`, through `JUDGMENTLLM_VERTEX_AUTH_MODE=api_key`.
`CredentialStatusV2` adds integer `status_version:2` for Vertex key/unsupported-mode
records, with the existing five safe fields. It rejects unknown fields and
cross-provider sources with content-free errors. Historical `CredentialStatus`
records, including default ADC unknown/google_adc, keep their exact shape.
The CLI envelope remains1. No key, private identity or ADC path is a run setting.
See [the user guide](vertex.md) and [deferred proposal](vertex-live-qualification-proposal.md).

Phase5D2a adds only the repository-private `VertexQualificationPlanV2` namespace:
complete four-case offline candidate seals and read-only reconstruction, distinct
from the unchanged deferred proposal1. The private project, full publisher
resource, source/SDK/price/artifact hashes and request commitments are sealed per
explicit authentication mode; reports expose only redacted routes and hashes.
Both API-key and ADC plans authorize zero requests and keep account eligibility
unverified. No production manifest/result/export/CLI envelope version changes,
execution authority, registry grant or historical evidence migration is introduced.


## Vertex qualification execution records (Phase 5D2b)

Repository-only executor authorization1 and report1 are separate from immutable
Vertex candidate plan2 and from every production/result/export/CLI-envelope schema.
Authorization binds plan/source, explicit authentication mode, credential-source
name, route hash, fixed model/endpoint/API/SDK, count and reviewed token/cost
reservation plus billable/full synthetic capture consent. Keys, ADC identities,
paths, tokens and headers never enter these records. The unchanged plan still
records zero authority; execution authority resides only in its private sibling.

Per-case reports distinguish consumption, confirmed forwarding/acceptance,
terminal/nonterminal state, canonical validity, exact reported-model identity,
text/native scope, original/presented orientation and nullable physical usage.
Response receipt, retained response, evidence receipt, assessment and normalized
result hashes are separate; case provenance and full report hashes are independently
reproducible. Missing evidence and unknown counts/costs remain unavailable.
Read-only report admission requires an independently supplied plan digest and the
exact clean source. [The executor guide](vertex-qualification-executor.md) defines
commands, state, privacy and recovery. No historical plan/evidence migration or
production qualification promotion is introduced.


## Vertex reviewed production selection (Phase 5D3)

`VertexSelectionV1` additively represents kind `native`, native support `supported`
and authority kind `reviewed`. Existing unknown defaults and serialized historical
values remain valid. Two private reviewed profiles bind original qualification
source, plan/report provenance and independent authentication/project/global route
commitments. Exact native JSON-schema one-trait scores and forced-choice winners
can execute through the existing manifest7/output7/request7/transport5 boundary.
See the [accepted records and compatibility policy](vertex-live-qualification-acceptance.md).

Adding a matching profile changes authority/context and frozen output/transport
commitments for that exact model/route, including text and candidate contexts.
Unmatched scopes retain the historical empty-profile identity. Old stores/plans
require their original clean source/dependencies; none are migrated or exempted
from checks. RunSpec3, SQLite2, canonical assessment2 and normalized JSONL/CSV/R1
remain unchanged. Production authority contains no qualification execution grant.

## Assessment presentation revision 2 (issue #38)

New preparations select `presentation_version: 2` independently of RunSpec and
provider protocol versions. Omission on persisted contracts, native sources,
template commitments or transport receipts means historical revision 1 and is
omitted again during serialization. Old prompt/schema/output interpretations
remain exact. [The compatibility guide](renderer-revision-2.md) specifies the
compound version boundary, recovery and qualification safeguards.

New CJ `winner_id` values are exact presentation aliases `essay_01`/`essay_02`,
resolved once through the committed occurrence's `presented_order` before
original-ID normalization. Ties retain explicit `tie` and null-winner semantics;
forced choice rejects extra fields. Rubric category labels/codes, all normalized
schema-1 columns, probabilities, expected scores and R exports are unchanged.

## Issue #56 cache policy

New OFF manifests carry strict integer `cache_policy_version: 2`.
OpenAI output and transport commitments carry the same revision. Historical
omission means 1 and remains omitted during serialization. The root RunSpec and
all provider protocols/results retain their versions. Sealed legacy auto remains readable.
OpenAI OFF bodies contain explicit-only cache mode and zero breakpoint markers.
See [the complete provider and migration contract](prompt-caching.md).

OpenAI usage semantics 2 adds reported cache-write detail paths and retains
cache-read/write overlap with input counts. Historical missing writes keep
semantics 1 and nulls, without backfill. Existing normalized CSV/R columns remain
unchanged; physical evidence keeps counts once per observation.

## Issue #57 explicit-cache offline candidate

Add RunSpec V3 `prompt.cache_breakpoints` entries and record their order in the
OpenAI output commitment. The explicit candidate seals cache policy revision 3,
plus wire, block layout and cache identity versions 1 in the physical transport
receipt. Each cumulative boundary commits its anchor kind, UTF-8 byte length and
SHA-256. The request binds this layout and the native format through the exact
payload commitment. Physical retries with changed membership derive a fresh
layout and receipt from their parent. Same-attempt recovery verifies the original
versioned receipt and payload. Advisory diagnostics are optional companion data
and carry their own estimator version. [Scoped explicit-cache contract](prompt-caching.md)

OpenAI Responses native Batch also uses revision 3, output commitment 4 and
manifest 13 for offline preparation.
The exact marked payload and keyed row are bound by the existing Batch member
and shard seals. Reconstruction checks the prompt, payload and row hashes.
Remote controls require separate qualification.
[Offline preparation scope](prompt-caching.md#openai-responses-native-batch-preparation)

## Issue #39 PR1 service intent and observation

RunSpec V3 adds optional nonsecret `account_scope` (opaque ID); omission is
excluded from serialization and V1/V2 reject it. `execution.tier` retains exact
provider values and remains requested intent in existing result/export `tier`.

New OpenAI/Anthropic/Gemini manifests, output commitments and transport receipts
carry optional `service_policy` with strict integer `service_policy_version: 2`,
provider, requested/wire tier, account scope and bounded deadline fields. Missing
records mean legacy policy 1 and remain omitted. No global schema, database or
normalized-result version changes. Inherited preparation reconstructs original
policy; changed tier/account cannot reuse a sealed physical identity.

A reviewed profile's optional `service_scopes` binds policy 2, normalized service
class and account scope within its exact provider/model/endpoint/mechanism/feature
identity. Empty historical scopes serialize as before and authorize no new
account/tier scope. New optional companion-receipt `service_tier` records the
policy, whitelisted reported tier, source, latency and provider-specific outcome
once per physical observation, including under minimal capture. It does not
create a normalized result column or grant support. See [service tiers](service-tiers.md).

An `unknown` nonstandard tier is incomplete service evidence, independent of
assessment validity. Commit valid normalized assessment rows before surfacing
the review-required stop. On restart, verified immutable tier receipts restore
the stop before any later submission; accepted observations can still be
recovered without replacement calls. `unexpected` mismatches remain integrity
failures. No schema field or automatic review-gate override is introduced.

## Issue #39 PR2-A typed reasoning controls

V3 adds optional `generation.reasoning: ReasoningSpec` with separately typed
`effort` and `mode`. Absent/null/empty intent serializes as before; explicit
string `none` remains requested effort. V1/V2 reject nonempty reasoning controls.
Existing numeric generation fields and normalized result/CSV schemas are unchanged.

`ReasoningCapabilities` records exact SDK/API/mechanism/account/tier control facts
separately from serving qualification. An optional `ReasoningPolicyV1` binds
explicit requested controls and their frozen interpretation into existing
output/transport commitments. Omission preserves historical bytes and hashes.
Private production profiles may contain separately reviewed `reasoning_scopes`;
empty historical scopes serialize as before and grant no explicit-control native
authority. No such production scope is installed by this change.

See [reasoning controls](reasoning-controls.md) for values, sampling restrictions,
the pinned Gemini SDK's original-proto field spelling, privacy and R acceptance.

## Issue #39 PR2-B repository study records

The repository-only `judgmentllm.study` workflow adds strict, independently
versioned suite/case/proposal, eligibility, per-served-outcome pricing,
authorization and budget-event records. These contain no credential values and
grant no production qualification. Original configurations remain RunSpec V3;
normalized results and all JSONL/CSV/R schemas remain unchanged.

Study configuration IDs commit original source digests, exact route/model,
scenario, tier, account declaration, service policy, capture and output cap,
independently of paths or clocks. Proposals additionally bind the clean source,
exact physical identities, SDK/API, native features and request/schema bytes.
Unknown account/pricing/billable-token gates remain blocked. Independently dated
authorization covers one exact proposal and the shared cumulative budget.
Suite starts, forwarding reservations, terminal evidence and campaign-wide holds
are durable; restart cannot renew their allocations or deadlines. Explicit
reasoning/sampling remains outside original study admission and retains PR2-A's
control-specific qualification requirements. See the
[study guide](../examples/study-native/README.md).

PR2-C adds the `reasoning_comparison` and `temperature_acceptance` suite names.
`Selection.control_condition` is optional (`A`, `B`, `T0`, `T1`); omission remains
omitted in serialized original records, preserving original identities. Explicit
conditions bind exact experimental configuration/generation and the extension's
8,192/4,096 caps, independently of the unchanged library. Eligibility and price
records bind that complete selection, so omitted-control proof cannot authorize
another control condition. Reports expose safe requested generation separately
from physical observed usage. Normalized result/export/R schemas do not change.

Original `Authorization` campaign defaults remain 66/USD10/39,600 seconds. Each
extension requires explicit 98/USD16/68,400-second consent; an independent
version-1 campaign-extension record adds the aggregate while preserving the
original immutable header and sub-caps. Existing durable ownership, checkpoint,
reservation and review-hold contracts apply to all four suites. No authorization,
credential access, billable call or production qualification is implied.

The operational launcher adds no authentication source or credential store to
these records. GNOME Keyring supplies only the existing selected environment
variables; independent `CredentialBinding` verification still applies. Study
`execute` accepts a transient bounded `max_new_cases` limit (1–98). It counts
new guarded HTTP handoffs and grants no authorization. No proposal, authorization,
budget event, request, normalized result or export schema changes. Read-only
reports add derived `suite_execution_state`, safe diagnostic/physical identity
metadata, and execution returns a transient `invocation` summary. Operator pauses
are inferred from incomplete terminal coverage and never rewrite historical
journals or start/deadline records. `check-admission` validates documents without
keys or a submission. See the [operator guide](../examples/study-native/live-qualification.md).


## M5 PR3 additive OpenAI Batch records

The offline Responses comparative scope adds the manifest-13 field
`native_comparative: true`. The seal commits the scope before any remote
control can open a provider transport. Omission retains the historical scope.
The existing prepared occurrence crosswalk and schema-1 pairwise result
and R export contracts apply to these runs.

An ordinary comparative submit returns the optional `create_receipt` in the
existing Batch status result and CLI envelope data. It is the original screened
accepted operation receipt, including the provider `remote_id`, local operation
`instance_id` and `intent_sha256`. The sender's credential verifier is private
to the store. Status inspection and unresolved submissions omit the receipt.

The private OpenAI study approval adds the optional
`limits.comparative_consent` marker for the comparative owner's charge and
provider-retention consent. New comparative grants also bind the owner's
`limits.max_spend_microusd` and the SHA-256 of the independent version-1
packet as `comparative_budget_sha256`. Earlier approvals omit the budget fields
and keep their canonical bytes and receipt-backed read scope. A new sealed
comparative qualification submit requires the original reviewed packet and
owner limit. The private packet and grant stay outside published results and
audit companions.

OpenAI generative Batch adds executable manifest 13, prepared request 10 (shared output commitment 4), typed OpenAI context/shard/source/ready/selection/admission facts and audit/report 2. SQLite schema 4, historical/mock manifest 12, normalized result/export schema 1 and CLI envelope 1 are unchanged. File bindings pin accepted job/input/role and Files id/purpose/strict byte size; only actual exact-size EOF exhausts a present source. [Record invariants](native-batch.md#pinned-source-bytes-and-real-eof).

The optional V13 `staged_partition: true` field identifies developer-only
OpenAI Responses rubric seals. When omitted, existing seals keep their
original bytes. The shard index commits encoded inputs and membership.
A staged seal is eligible for offline inspection and has no remote authority.

## M5 PR4 additive Anthropic Batch records

Anthropic Message Batches add manifest 14, prepared request 11, output commitment
5 and audit/report 3. Initial and child shards seal the complete direct POST
body. V14 readers select the Anthropic receipt type for retry, recovery and
audit. The member receipt separately records the provider's outer
classification. Typed HTTP header and completion facts reference eligible
private control evidence in the existing schema-4 artifact store. Audit 3
verifies these references and their capture mode when reopening a named cut.
The 11 companions retain their existing formats. [Anthropic evidence contract](native-batch.md#anthropic-messages-batch-m5-pr4).

Ordinary Haiku and Sonnet submit return the existing typed Anthropic create receipt in
`BatchRunStatusV1.create_receipt`, including provider creation and expiry timestamps.
The private sender commitment stays in the run store. Normalized results and
audit 3 use the original operation and keyed member evidence.
[Ordinary Haiku scope](native-batch.md#ordinary-haiku-submission-and-collection) ·
[Ordinary Sonnet scope](native-batch.md#ordinary-sonnet-submission-and-collection)

Manifest 14 records `native_comparative: true` for the exact Haiku and Sonnet
native comparative scope. The field is omitted on text and rubric seals.
The bounded ordinary comparative path reuses the same typed create receipt,
prepared occurrence crosswalk and schema-1 outcomes. Only the winner is
supplied by the native schema. Probability and confidence fields stay null.
[Ordinary comparative scope](native-batch.md#ordinary-comparative-submission-and-collection)

### Original Anthropic Batch create proof v1

`batch create-proof --json` uses the CLI envelope's `run_id` and returns
`proof_version: 1`, `source_manifest_sha256`, `state`, `acceptance` and
`create_proof_sha256` in `data`. An accepted proof's `acceptance` contains
`schema_version: 1`, the exact `run_id`, `source_manifest_sha256`, `shard_id`,
`submission_id` and `create_receipt`. The typed original receipt contains the
provider job ID in `remote_id` and the original creation and expiry timestamps.
The submission ID is the receipt's operation instance ID.

The commitment is the semantic SHA-256 of the acceptance object, using
canonical JSON for `[1, "anthropic-batch-create-proof-v1", acceptance]`.
It is stable across local projection, collection and audit publication.
`unresolved` means the store has no verified committed acceptance.
`mismatch` identifies a seal or expected commitment disagreement or
inconsistent durable evidence. Both states return null for `acceptance` and
`create_proof_sha256`. The optional collection echo uses the same field name.
[CLI usage](cli-spec.md#original-anthropic-batch-create-proof)

### Ordinary Anthropic original partition and cuts

An ordinary V14 study seal has an `ordinary_partition` with
`envelope_version: 2`, the encoded input byte and physical request limits per
job, and the result source allowance. The existing shard index commits each
original shard, its ordered member identities and exact framed input.
Historical pilot seals omit the partition and keep the single-job proof.
Historical wave partitions omit the envelope version and keep their own
bounds. Study status advertises `anthropic_capacity` and copies the aggregate
original and accepted job counts to each page of `original_jobs`.

Each wave status under `original_jobs` reports its original ordinal and
shard ID. An accepted wave carries the same version-1 Anthropic create
identity as a single job and that identity's `create_proof_sha256`. The
proof also checks the owned account, per-shard claim, original create intent
and the committed receipt binding. The per-job proof uses the manifest seal
and explicit original shard ID. A retained receipt can precede submission
projection.

Multi-job V3 audit companions keep the existing record shapes and IDs. A
wave cut commits the event, fact and result watermarks and covers the whole
sealed job list. Before acceptance or collection, a prepared job or member
can have a null submission or null evidence. A later cut can add exact
observations and outcomes without changing a previously published cut.
Proof-pinned settled publication retains its single-job scope. The explicit
retry can register one or more bounded child jobs in one transaction
after every original wave has settled. The one-job authorization keeps
its existing shape. An authorization with multiple children commits
their ordered shard identities and the full request selection. The retry
selection and status use `create_proof_sha256` for the semantic
digest of the original create proofs in seal order, under domain
`anthropic-original-retry-creates-v1`. Each entry is the individual
original job's create proof digest. A later audit includes the registered
child jobs and their parent-linked physical attempts. A study retry keeps
its staging pages outside the authorization record until all members and
children can be registered together. The registered plan commits the
retained plan body by exact artifact identity. Jobs awaiting dispatch have
null acceptance and their members have null result evidence.
An earlier named audit retains its original scope.

### Original OpenAI Batch create proof v1

For an ordinary direct OpenAI Responses rubric batch,
`batch create-proof --json` uses the same version-1 envelope and acceptance
fields. `create_receipt` is the original OpenAI Batch operation receipt.
Its `remote_id` is the accepted Batch job and its operation instance ID
equals `submission_id`. The receipt's `intent_sha256` commits the original
create intent, including the prepared shard and request payload digest.

The digest uses canonical JSON for
`[1, "openai-batch-create-proof-v1", acceptance]` and is stable across
projection and collection. A retained verified acceptance may precede
local job projection. `unresolved` means there is no verified acceptance.
`mismatch` covers conflicting evidence, including a missing original
receipt for a projected accepted job, a changed seal, or an expected proof
disagreement. In both states `acceptance` and `create_proof_sha256` are null.
[CLI usage](cli-spec.md#original-openai-batch-create-proof)

Gemini Developer Batch manifests 15 and 16 record `native_comparative: true`
for the exact offline comparative scope. The field is omitted on text and
rubric seals. The existing prepared occurrence crosswalk, schema-1 pairwise
results and audit V4 carry occurrence identity, the supplied winner and
once-per-member usage. [Gemini comparative Batch](native-batch.md#native-comparative-preparation)

### Settled direct Batch cut v1

`BatchSettledCutV1` is the optional `settled_cut` in the collection and
verified audit reports. It carries `schema_version: 1`, `run_id`,
`store_sha256`, `source_manifest_sha256`, `provider`, `model`,
`create_proof_sha256`, `bundle_id` and `audit_manifest_sha256`.
The audit digest is the SHA-256 of the exact V2 or V3 manifest bytes.
The store commitment binds the resolved store path and the local directory
and registry file identities. Keep the original store for verification.

The registration identifies the cut whose event, result and fact watermarks
were current under the registry write lock when collection was verified
settled. The original acceptance must be present at that fact watermark.
The named verifier checks the registration against the saved audit and
reverifies the original receipt. Existing audit manifests and companions
retain their versions.
[CLI usage](cli-spec.md#settled-direct-rubric-batch-audit)
