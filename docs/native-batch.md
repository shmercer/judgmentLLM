# Provider Batch execution

For a new run, use the [current researcher workflow](public-execution.md)
with OpenAI Responses, Anthropic Messages or Gemini Developer. Prepare and
inspect locally. Submit only when you intend to send requests. Collection can
read already accepted jobs, and advancing waves explicitly can authorize
further submissions. Vertex AI has a separate [standalone regional BigQuery
workflow](vertex.md#bigquery-resources-for-vertex-native-batch). Native
Decisions has no provider Batch mode.

This reference retains provider sizing, saved-run behavior, and historical
manifest and recovery details. Earlier OpenAI V13 and Anthropic V14
preparations use the compatibility rules documented in their route sections.

## Offline Batch job sizing (issue #114)

After `prepare_batch` or `batch prepare`, use the Python API to size candidate
jobs for the original physical requests in a sealed run. For a managed run,
pass the same project folder and run ID as on the CLI. The planner reads the
verified original without submitting jobs.

```python
from judgmentllm import BatchJobSizeV1, plan_batch_jobs

plan = plan_batch_jobs(
    "001",
    store="run-data",
    targets=BatchJobSizeV1(max_requests=16, max_input_bytes=100_000),
)
```

`BatchJobPlanV1` carries the run ID, original manifest SHA-256, route and
`execution_readiness="not_assessed"`. The report has separate provider hard
limits, frozen preparation limits, local route limits, operating targets and
effective input limits. The planner uses the smallest known limit in each
dimension. Public Batch job limits from provider docs use decimal MB and GB.

| Current study route | Default per job | Supported override per job | Provider input limits and admission |
| --- | --- | --- | --- |
| [OpenAI Responses, ordinary V3 waves](#ordinary-openai-responses-original-waves) | 5,000 requests or 32 MiB JSONL | Up to 25,000 requests and 128 MiB | 50,000 requests and 200 MB per file. The model input-token queue can reduce the effective job size. [OpenAI Batch](https://developers.openai.com/api/docs/guides/batch#rate-limits) |
| [Anthropic Messages, V14 study envelope](#ordinary-anthropic-messages-original-waves) | 5,000 requests or 32 MiB encoded POST body | Up to 25,000 requests and 128 MiB | 100,000 requests and 256 MB per POST body. Admission also depends on the account's shared request queue. [Claude Batch](https://platform.claude.com/docs/en/build-with-claude/batch-processing) |
| [Gemini Developer, V20 Files input](#study-scale-gemini-batch) | 5,000 requests or 32 MiB JSONL | Up to 25,000 requests and 128 MiB | 2 GB per input file. Admission also depends on the Developer project's model input-token quota. [Gemini Batch](https://ai.google.dev/gemini-api/docs/batch-api) |
| [Vertex AI, V21 regional BigQuery input](#study-scale-gemini-batch) | 5,000 requests or 32 MiB encoded rows | Up to 25,000 requests and 128 MiB | 200,000 requests per job. Shared service capacity, regional availability and BigQuery limits also apply. [Vertex Batch](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference#quotas_and_limits) |

Each study job splits at the first limit the next physical request would
exceed. Result ceilings are separately sealed. OpenAI Responses V3 permits
256 KiB per record. Anthropic study permits 64 KiB per framed record. Gemini
study permits 512 KiB per record on each backend. The source bound also
depends on the applicable seal and job size.

Historical OpenAI Responses V2 caps originals at 512 requests or 32 MiB.
Earlier Responses envelopes and Chat Completions retain their sealed limits.
Earlier Anthropic Messages envelopes include the 512-request/4 MiB and
640-request/32 MiB partitions. Gemini Developer V15–V19 retain the
16-request/16 MiB input envelope. Their result File ceilings are 64 KiB in
V15 and V16, 128 KiB in fixture V17 and configured V18, and 8 MiB in V19.
V19 permits up to 512 KiB per record. Synthetic Batch keeps its fixture
preparation limits.

Result record and source ceilings apply to provider output. Fitting the input
envelope alone leaves result fit and route admission unassessed. Existing
single-shard public admission applies where documented, along with model,
format, capture, approval and invocation checks.

Jobs are contiguous partitions in original run order. Each member carries
its original shard, request, attempt, key, position and row byte commitment.
Grouped tasks in one physical request count once. Repeated or reversed
comparisons keep their original occurrence identity and can join the
[prepared crosswalk](#prepared-comparative-occurrence-crosswalk) by attempt.
The planner verifies the sealed shard index and checks each initial member
receipt's length and digest against its physical row in the retained shard.
It reads input in bounded chunks and checks the same bytes against the shard
seal. JSONL lengths include the LF. Messages sizes include the array wrapper
and commas. A request exactly at the cap fits, and a request too large for an
empty job fails with its position and byte requirement. Nonempty plans require
retained input from full capture. The Python report keeps its jobs in memory
and carries no raw request text. Retries are outside its initial membership.

### Offline input-token estimates (issue #221)

Pass `schema_version=2` to opt in to a `BatchJobPlanV2` report with input-token
estimates. The default call returns the original `BatchJobPlanV1` sizing
report and skips estimation.

```python
plan = plan_batch_jobs("001", store="run-data", schema_version=2)
```

`available_queue` optionally records the caller's known remaining allowance
for the run's account scope. Omission leaves it unknown. OpenAI and Gemini
Developer use model-scoped enqueued input tokens. Anthropic uses queued
physical requests shared across models, so this report can count its demand
exactly in `queue.demand`. That field remains null for the token-based
queues. In V2, offline estimates appear in `estimated_input_tokens` on the
member, job and queue. Job and queue estimates sum the physical members once.
Any unknown member makes the corresponding total unknown. An empty plan for
an estimable route has a queue estimate of zero. Queue availability and
estimated demand are reported separately from the per-job sizing rules.
[OpenAI queue](https://developers.openai.com/api/docs/guides/batch#rate-limits) ·
[Gemini queue](https://ai.google.dev/gemini-api/docs/rate-limits#batch-api) ·
[Anthropic queue](https://platform.claude.com/docs/en/api/rate-limits#message-batches-api)

The `padded_wire_bytes_v1` method applies to the sealed cache-off OpenAI
Responses and Chat Completions and Gemini Developer text-input formats,
including the supported native JSON Schema outputs. It budgets one token per
verified UTF-8 JSONL row byte, including the wrapper and LF. The row already
includes the full rendered text, exemplars and any native schema. The method
adds the whole row byte count again to allow for an extra serialized copy of
the schema without parsing or buffering the row. It adds 4,096 tokens for
framing and possible injected instructions, rounds up to a multiple of 1,024
and uses a minimum of 8,192 per member. This adapts the Gemini offline
qualification allowance to the locally compiled text wire formats. JSON
escapes, the extra copy and the minimum can substantially inflate the
estimate. Treat it as a heuristic for offline demand comparisons. Provider
tokenization and server-side expansion remain unverified. Actual quota and
observed usage require separate evidence.

The method and estimates are null for OpenAI explicit-cache requests, whose
server-side cache framing and token accounting remain unverified. They are
also null for Anthropic and synthetic members and jobs, where token estimates
do not apply.

Default output continues to validate with a strict V1 reader. Readers that
accept both report versions can select the model by `schema_version`. The
report is a Python API output.

### Offline capacity-wave selection (issue #221)

For new managed cache-off native study runs, ordinary submit can start
multiple original jobs in a single pass. Local operations remain bounded.
Previously sealed runs use their saved scheduling policy.

An optional `execution.batch_capacity` in the Python run specification or
CLI configuration supplies a queue allowance. For example,
`{"basis": "available", "amount": 10000}` states the space available to
this run. `"total"` states the provider's total pool for the applicable
account or project, which may contain other work. In R, supply
`batch_capacity = list(basis = "available", amount = 10000)` when
preparing the native Batch run. The allowance is measured in queued physical
requests for Messages and estimated model input tokens for Responses and
Gemini Developer. Grouped traits in one provider request consume one
Messages queue unit. The offline token estimator uses padded serialized
input bytes. Its conservative estimates can yield smaller jobs than the
provider would accept. Keep the configured allowance and actual provider
processing status distinct from per-job request and file-size targets.

Provider-side work outside the records the scheduler can verify also uses
queue space. A total limit accounts for observed outstanding reservations in
the same managed store matched to the same configured credential. For
token-based limits the model also has to match. Enter the space currently
free when preparing a run with an available allowance. The scheduler
deducts that run's active reservations and known overlapping reservations
created since preparation began. Unknown creates retain their reservations.
Capacity held by another saved run uses its latest verified status. Refresh
that original to recognize a completion the backend has yet to observe.
The optional allowance describes local scheduling. The provider determines
whether to accept each new job. Omit the allowance for ordinary provider
admission. Use an explicitly advancing wait to start queued originals and a
collect-only pass to read accepted work. A local time or work limit can end
either kind of pass while jobs or results remain pending. Continue from the
same saved run. Status describes locally retained provider observations and
reports any verified local reservations within the configured scope.
For Responses, the scheduler also checks the documented create rate against
recent managed creates it can attribute to that credential in the same store.
A recorded HTTP 429 on upload or create is visible in Batch status as
`provider_pressure`. The scheduler stops further submissions in that pass
and keeps the exact operation held when acceptance or nonacceptance is still
unresolved. Collection can continue for verified accepted jobs. Keep the
original run and reconcile the uncertain operation before replacing its work.
Gemini Developer applies the published concurrent-job and File storage limits
to known work within the same credential scope in the managed store. Uploads
with uncertain acceptance hold space. Acknowledged upload reservations account
for the documented File retention period independently of job completion.
Other clients and generated Files can consume more space. The provider
enforces actual project limits.
[Gemini Batch limits](https://aistudio.google.com/docs/rate-limits#batch-api) ·
[Files API storage and retention](https://aistudio.google.com/docs/files#usage-info)

The private selector takes a V2 plan and an already classified synthetic
job-state snapshot. State keys include the source seal and ordered member keys
so changing job partitions requires matching state. Only explicitly eligible,
unsent jobs are candidates. Missing, pending, uncertain and accepted state
retains demand. A verified terminal job or definitive rejection contributes
zero to this calculation and remains ineligible. These dispositions are inputs
to the calculation. A later integration must establish them through the
original receipt and reconciliation contracts.

An account limit caps the pool. Available capacity also depends on occupancy.
A provider listing can omit work, and OpenAI Background work can share the
Batch queue. The selector accepts verified fixture evidence tied to the
same account, actual pool, provider and queue unit. Token pools also match
the model. Anthropic counts physical requests across models in the same
pool. The planning target is the
account limit times an integer utilization percentage (default 80%),
rounded down, less retained in-plan demand, retained demand outside the plan,
and other independently established occupancy. These demand sets are disjoint.
The plan's caller-supplied `queue.available` is separate from this evidence.

Jobs are considered in plan order. A known job that exceeds the remaining
planning target is skipped. When capacity evidence is incomplete, a wave can
include one candidate, subject to any known ceiling. A job with unknown demand
can also be considered alone. A fully used target selects no work. Token
demand comes from the V2 estimates and stays unknown when an estimate is
missing. Wave output is advisory, including when all fixture inputs are known.

### Initial local wave reservation (issue #221)

The private reservation seam rechecks a saved V2 plan against the sealed
preparation while holding the run's executor lock. It uses the unknown-quota
policy to claim one initial job. Under the owner-checked SQLite transaction,
it rechecks the seal and start state, including durable stop references and
any registered operation intent or submission.

The transaction registers one content-addressed reservation per run in the
existing artifact registry. The record carries the ordered job membership,
row commitments and planned demand. While the run remains eligible, an
exact replay returns the same reservation. A different wave conflicts,
including a repartition that overlaps an already reserved member. Only a
committed registration counts, and ownership turnover or a transport
failure leaves it held.

The reservation is an advisory claim in that local registry. The existing
artifact registration event advances the watermark for new audits.
Previously published cuts keep their original watermarks, and V1 and V2 plan
encodings remain the same.

### Owned Responses follow-up claim (issue #221)

The private follow-up seam covers two already sealed, full-capture direct
Responses rubric shards. Both saved V2 partitions must match the original
shards. The owner verifies the first shard's upload and create journal,
retained create receipt, completed Job and exact member outcomes. For each
present File, the collector marks the exhausted cursor's owned registration
after reading the declared bytes through EOF and confirming the File metadata
again. Release checks that registration at the named cut and rebuilds the
screened prefix from the original member receipts. Historical exhausted
cursors without the collector mark leave demand held. The named audit must
verify against the original store and cover the current fact and result
watermarks before the claim transaction commits.

The owned proof reads use the guarded Batch readers throughout the claim:

- Plan verification reads the sealed manifest, shard and member receipts,
  and the exact framed input through bounded readers. The named audit uses
  the existing verified registry snapshot and guarded companion streams.
- Release verifies the retained intents and operation facts, named upload,
  create and member receipts, terminal Job and pinned status, readiness,
  admission, absence, File bindings, and cursors. Release rereads require
  retained terminal Job and readiness facts even outside wait mode. Source
  settlement uses the already verified intent and create receipt.
- The claim transaction uses bounded reads for named stop and surviving
  upload receipts, the File-binding reread and existing claim. It registers
  the identity returned by the bounded artifact publisher. Registry order,
  member outcomes, and claim watermarks come from SQLite. Checks for an
  orphan upload object require only file existence and never open it.

One owned artifact records the release and the next reservation together.
After a process exit, a new owner can reuse that exact claim while the next
shard remains prepared and the registry and retained evidence establish that
it is unsent. Surviving upload intent artifacts, owned registrations,
diagnostics and receipts retain demand even when an operation row is
missing. The claim conveys local eligibility. Public admission and create
proof still require one shard.

### Ordinary OpenAI Responses original jobs

A normal `batch prepare` partitions full-capture, cache-OFF V3 Responses
native rubric and independent forced-choice comparative runs. This scope
requires an explicit generation output cap and omitted sampling. Preparation
commits the exact encoded input and original partition membership to the seal.
The wave contract applies to multi-job runs, single jobs above the historical
32-request or 128 KiB input envelope, and single jobs prepared with explicit
OpenAI job controls. Other one-job runs use the existing single-job receipt.

New V3 wave seals default to 5,000 requests or 32 MiB of encoded input per
job. They admit configurable targets up to 25,000 requests and 128 MiB within
the model queue allowance. Job metadata is paged, with no 32-job ceiling on
new seals. Older seals keep their committed input and result limits. [Queue planning and collection bounds](#ordinary-openai-responses-original-waves)

`batch submit` starts the first original wave. `batch resume` can advance one
eligible original job in seal order. `batch collect --wait --advance-waves`
can start the first wave and continue through eligible original jobs within
the bounded invocation. Plain status refresh, wait and collect operate on
accepted jobs. Local status and named provenance audit reads work offline.

The next claim records the prior create receipt, terminal status and exact
collector-owned EOF digests after verifying the member receipts, observations,
retained response bytes and normalized result links. Missing, conflicting or
unexhausted evidence holds capacity. A V3 mutation pass verifies the exact
retained bytes once under its run owner. Each forward rechecks the terminal
source proof, current conflicts and the generations of the verified files.
Subsequent invocations verify the evidence again. Each upload and create uses the owned
operation journal and publishes a receipt before local projection. A retained
upload receipt can support the create against the original input file when
the journal proves that create is unsent. Unknown acceptance holds its slot
across invocations.

Use a named V2 provenance audit for a partial or final wave cut. Once all
original waves are settled, use the explicit Responses retry workflow to
submit eligible failures in the same run. The [installed CLI fixtures](../tests/test_openai_original_waves_cli.py)
use reduced limits and an independent synthetic forwarding ledger.

### Multi-job development witness and follow-ups

Developer-staged preparation can seal smaller job partitions for full-capture
OpenAI Responses native rubric fixtures. The freezer checks its own config
snapshot before reserving a run. The V13 seal identifies staged partitions and
commits each shard and encoded input through the existing index. Local audit and plan verification can inspect these privately staged seals.
Common remote controls refuse these seals before route selection. The ordinary
path uses its own seal field and leaves the single-job create proof and
settled-cut contracts intact.

1. Seal executable partitions from the exact framed payloads in a new
   commitment, preserving original member identities and historical receipts.
   Extend route-specific admission with per-shard operation intents,
   credential/carrier binding and immutable create receipts. Recover each
   original job in a fresh process, including an acknowledgment saved before
   projection and an unresolved acknowledgment on one shard with an accepted
   sibling. Apply existing stop and sender fencing.
2. Prove result-stream admission for each new envelope. Bind each source to the
   original job, screen and account for bounded records and bytes through real
   EOF, resume fair collection across siblings, and exercise missing,
   reordered, duplicate and conflicting rows. Require a demonstrated output
   envelope or reviewed streaming change before widening Anthropic comparative
   admission. The current envelope covers one maximum-size frame per member of
   the 27-member pilot. A below-cap POST can produce a much larger result
   source, and a larger source ceiling can exceed the invocation's available
   step or byte budget. Review held Gemini
   execution separately against its pinned grant, File and stream bounds. At
   publication, bind a multi-job settled cut to the complete verified acceptance
   set and one audit watermark. The existing settled-cut contract binds one
   create proof.
3. Add waves after exact jobs and receipt-bound accounting exist. Prefer
   reliably discoverable actual allowance for the account and model scope,
   with other queued work and headroom accounted for. When that metadata is
   unknown, schedule automatically and conservatively under the lowest
   documented policy eligible for the requested route and model. Treat that
   policy as an operating bound and leave the account's tier and actual quota
   unknown. Utilization-based sizing needs reviewed per-job input-token
   evidence for OpenAI/Gemini, including prompt, exemplars and schema, or exact
   physical counts for Anthropic. Calibrate the offline estimates against
   provider accounting before relying on them for admission. Persist
   reservations and provider-confirmed release across fresh processes.
   Subsequent waves admit eligible unsent work.
   Recover accepted or uncertain operations through their original bindings
   and reconciliation, with no re-dispatch.
4. Save one installed synthetic multi-job R run after those lifecycle changes.
   Keep the backend identity, run and store, manifest seal, original per-shard
   create proofs and the explicit verified audit cut. Reopen in a fresh
   process and use jsonlite to join by attempt/member across jobs. Check
   leading-zero IDs, occurrence order and orientation, partial and final
   outcomes, missing values, scale maps and usage once per physical request.
   [Existing R Batch checks](r-interoperability.md#m5-pr2-native-batch)

The [two-wave Responses fixture](../tests/test_openai_batch_waves.py) runs a
saved V2 plan against two already sealed shards using two requests per shard
and a 32 KiB input target. The fixture's synthetic pool fits one job at 80%
utilization. The fixture rejects an audit recorded before EOF, exits
after the follow-up claim, and exits again after the second create receipt.
Losing either create acknowledgment retains its demand across restart. The
fixture uses the existing SDK mock, operation journal and audit readers.
Repartitioned executable inputs, larger request/result envelopes and live
account capacity require separate evidence.

## Retained PR2 contract

PR2 provides durable batch orchestration with an
offline `mock/synthetic` consumer. It requires RunSpec V2, `batch_native`, cache
`off`, no tier and no bulk-live limits. Other routes, Decisions, explicit caching
and incompatible modes fail before credentials, SDK clients or network access.
The existing production registry and live/bulk-live gates are unchanged.

## Ownership and versions

| Owner | Contract |
| --- | --- |
| `preparation/batch.py` | Frozen original task/request/attempt membership, exact V2 prompt/payload commitments, deterministic ordered shards |
| `batch_models.py`, `persistence/native_batch.py`, SQLite schema 4 | Immutable operation intents, receipts, job-to-member evidence bridge, stop commands, cursors and audit facts |
| `execution/native_batch.py` | Exclusive ownership, bounded invocation admission, receipt-first recovery, cancellation, collection and existing result interpretation |
| `execution/retry.py`, `preparation/batch_retry.py` | Existing explicit scientific retry authorization and cap; a new attempt and child shard, never a submission retry disguised as a new judgment |
| `providers/batch_protocol.py`, `providers/batch_mock.py` | Narrow encoding/evidence seam and independent synthetic service ledger; no live provider submission is reused |
| `native_batch.py`, `batch_cli.py` | Public Python services and thin machine-envelope CLI controls |
| `execution/batch_exports.py` | Normalized files and job/member/operation/control companions from one SQLite audit cut |

Fresh stores use schema 4. Readers verify historical schema 1/2/3 checksums and
structures without migration, backfill or changing their statements. Native batch
requires a fresh schema-4 store. A historical run keeps its original executable
manifest; only native batch uses manifest 12. Normalized JSONL, lossless CSV and
R audit schemas remain version 1. Historical status serialization omits the new
optional `batch` detail.

Preparation freezes every scientific request before any remote operation. Member
keys bind run, request and attempt; shard identities and order are deterministic
for that sealed preparation. Splitting respects immutable member and byte limits
(mock defaults: 1,000 members, 16 MiB input and 1 MiB result record). It never
truncates a member, changes request grouping or drops exemplars. A child retry
uses the original authorization, selected task subset and proven parent receipt.

PR3+ own real routes, wire formats, service idempotency/fencing capabilities,
transport qualification and paid acceptance. The synthetic protocol, IDs, limits
and fixture flags declare no real provider behavior. In particular #249's
`store=false`, provider output caps and adapter wire fixtures remain deferred.
The core preserves existing immutable omission/presence and payload distinctions;
it adds no provider policy. #57 is no caching qualification.

## Operations, recovery and stopping

A scientific attempt is not an upload/create/cancel operation. Each logical
operation has immutable instances numbered 1–3, including the initial instance.
SQL and service guards enforce one forward per instance and the cumulative cap
across restarts. An immutable intent and exact authorized body commitment are
durable before forwarding. An authorized receipt is durable before acceptance,
member accounting or results are projected into SQL. Recovery reads that receipt
first, then reconciles only the original operation if needed.

The operation journal is its transactionally registered immutable intent artifact
and `batch_operations` row. Unregistered content-addressed artifacts authorize
no forward and consume no instance debit. No named owner-specific intent reference
is published before that transaction; death there cannot poison a later permitted
initial send. A registered operation with unknown acceptance still requires the
original receipt/reconciliation and cannot use this uninvoked boundary to resend.

Unknown acceptance remains unresolved. Absence, stale status, timeout, a 503 or
an unavailable lookup never proves nonacceptance. A later explicitly initiated
invocation may allocate a successor only after authoritative nonacceptance for
that exact immutable operation and a fence that prevents the earlier sender from
forwarding. A delayed stale sender must be rejected before its effect; server
deduplication alone is insufficient. No invocation automatically allocates a
successor after learning rejection. Reading again never authorizes sending again.

`stop_batch` and ordinary `cancel_run` durably stop local scheduling. Remote
`cancel_batch` additionally records a distinct sticky cancel-all intent, including
when no job is known. The command reference precedes SQL projection and is replayed
before control work after a crash. Stop prevents upload/create and scientific
retry. Receipt-first late discovery may establish the original accepted job and
admit its eligible initial cancellation. An uncertain cancel is reconciled first;
it is never redelivered without authoritative nonacceptance plus the old sender's
fence. Known terminal jobs need no new cancel. Results remain collectible after
either stop or cancellation.

For a saved managed research run, use `batch stop --run ID --store STORE
--expected-seal SHA256` for a permanent local stop. The same checked stop is
available for managed generative live and bulk-live through `runs cancel`
with the saved seal. The command works in a second session while the original
executor holds the run. The checked stop and final send guard are ordered in
the catalog. The executor can retain late responses from earlier sends.
Gemini Developer can finish the exact upload already admitted before the stop.
Starting another upload, creating a Batch job and sending new cache or retry
work require their own forward admission. A failed stop write requires a new
status check before drawing conclusions. Ctrl+C interrupts the invocation.

Use `batch cancel --run ID --store STORE --expected-seal SHA256` for explicit
remote cancellation of an ordinary managed OpenAI Responses or Anthropic
Messages run with its original credential. A valid cancel stops local
scheduling and takes a checked snapshot of up to 128 exact accepted jobs.
It only sends to verified targets from that snapshot. A busy executor
leaves the remote action unqueued. Stop locally and request cancel after
the executor drains. A lost acknowledgment remains held and collect-only
can still retrieve the same original jobs. The cancel reply includes a versioned `data.cancel_pass` with the selected
count, an additional-eligible flag, and counts for unattempted targets,
failed status reads, verified terminal jobs, jobs already cancelling,
acknowledgments, unknown sends and refusals before forwarding. The
additional-eligible flag is clear when exactly 128 eligible jobs remain.
A fresh explicit cancel considers newly verified jobs and untouched jobs
before targets whose status read already failed. The original create and
exact job ID both bind the cancel authority. Acknowledgment and terminal
provider status are distinct. Keep late results
and reopen named partial cuts using the saved run. After a local stop,
a named cut can be published without a credential even when the first
create remains uncertain. The cut retains the full original plan and
leaves unresolved attempt usage unknown. When exact-job reconciliation is
available, later evidence creates a new cut. Legacy status, collect and
resume can use retained stop and cancellation evidence. An old cancel-all
record alone conveys no new cancellation authority on those paths.
Gemini Developer supports local stop and same-job collection.

Each control invocation has a shared finite deadline and counters. Defaults are
30 seconds, one status poll, 1,024 I/O steps and 128 returned rows. All adapter
operations, reconciliation, reads, payload chunks and stream advances consume
that budget; result chunks are at most 64 KiB. Poll sleeps occur only between
admitted polls. Exhaustion stops admission and leaves unknown work unresolved.
Cancellation/timeout drains in-flight work and closes streams while retaining
the lifetime run lock. Cleanup can outlast the admission deadline; there is no
detached sender or background mode. These are admission bounds, not guaranteed
provider spending limits. Unknown token counts and costs remain null.

Fresh cancellation of the public invocation task drains owned work, records one
local scheduling stop under ownership, then propagates cancellation. A deadline,
child self-cancellation, inherited cancellation count or nested payload timeout
does not authorize that stop. Already-returned mutation acknowledgments are
screened and durably published before acceptance is projected and before the
stop; this permits later receipt-first recovery without another send. Integrity,
storage and stop-publication failures retain their existing safe diagnostics.

## Screening and result evidence

The adapter must authorize control/result representations, member keys and
source/cursor identities in memory before any durable hash, staging file,
receipt, SQLite row, WAL, or export. A successful typed parse alone does not
authorize arbitrary provider fields or identifiers. Status must match the exact
accepted submission and remote job.

Every Batch provider must preserve durable private HTTP diagnostics for each
physical call. Record screened status and request ID as soon as headers arrive,
then attach an allowlisted error code or fixed interruption code when known.
Full capture may retain complete eligible control bodies or screened derivatives
under the route's byte and deadline limits. Minimal capture may keep permitted
digests and typed metadata. Withhold unsafe bytes and their hashes in either mode.
Diagnostics do not prove mutation acceptance, source progress or retry eligibility.
PR4 implements this requirement for Anthropic. OpenAI's existing projection-only
control retention is accounted for in its separate diagnostics work.

Member receipts distinguish:

* **Safe original:** the original representation is authorized; its hash may be
  recorded. Full capture retains the canonical screened row separately.
* **Allowed derivative:** documented authentication/raw-marker fields are removed
  before hashing or persistence. The original hash is absent; disposition is
  `redacted`. A synthetic fixture commitment also excludes raw markers.
* **Withheld:** unsafe/unknown member or source keys and unapproved representations
  yield only a fixed diagnostic tied to an already authorized source position.
  Neither prohibited bytes nor their hashes are retained. No outcome is invented.

Full capture retains the approved row; minimal capture records its permitted hash
and typed evidence only. Minimal recovery requires the original service to return
that row when normalization was interrupted. An existing full receipt can recover
without result retrieval. Original source-generation/snapshot permissions still
apply. API keys are never read by this consumer.

Output and error sources are consumed independently and may arrive out of order
or contain only errors. Attribution uses immutable member keys, never response
position. A typed cursor binds the accepted submission, immutable source,
position and approved-prefix chain. It advances after durable member/result work.
Member completeness is separate from source exhaustion. Collection keeps reading
bounded unread output and error suffixes after every member has an outcome.
The original mock service commits an immutable, job/payload-scoped index of
screened prefix hashes before returning results. Collection authenticates that
bounded typed metadata and compares the saved prefix before requesting its unread
range. Each new screened row must match the index before receipt/cursor admission.
The cursor pins the service commitment; a historical cursor without that pin must
still match the authoritative prefix. This is source evidence, not a cached local
verification claim. Index reads and range streams share the fixed invocation
byte, deadline and step budgets; exhaustion cannot advance the cursor. No budget
is raised to fit a prefix, and no scientific attempt or send is added. Only an
observed source EOF records `exhausted=true`. Historical cursor bytes omit this
additive false-by-default field and establish no EOF proof. Unread sources keep
current recovery status unresolved even when all member outcomes are proven.
Duplicates are idempotent. A conflicting member or terminal status preserves
proven prior results and old exports while adding current unresolved conflict
evidence. Terminal job status never fills in missing members. Usage belongs once
to each proven scientific member receipt, not to every trait result or poll.

## Public controls and audit files

Python exports `prepare_batch`, `submit_batch`, `get_batch_status`, `poll_batch`,
`collect_batch`, `resume_batch`, `cancel_batch`, `stop_batch` and
`export_batch_provenance`. Submit/poll/collect/resume/cancel have `a`-prefixed async
counterparts. Synchronous controls reject use inside a running event loop.
`BatchMockOptions` selects the original independent service ledger, immutable
synthetic fixture and limits; `BatchControlOptionsV1` supplies invocation bounds.
An explicit `RetrySelection` is accepted only by resume, preserves the existing
scientific-attempt cap and requires existing completed-task permission when
applicable. Stop cannot be undone by supplying another retry ID.

```console
judgmentllm batch prepare --config run.json --run 001 --store private/store --json
judgmentllm batch submit --run 001 --store private/store --json
judgmentllm batch status --run 001 --store private/store --refresh --json
judgmentllm batch collect --run 001 --store private/store --max-result-rows 1 --json
judgmentllm batch resume --run 001 --store private/store --json
judgmentllm results provenance --run 001 --store private/store --json
```

`status` without `--refresh` is a local snapshot with no adapter or source access.
`get_batch_status` returns `source_manifest_sha256`, the lowercase SHA-256 of
the exact original sealed manifest bytes. The reader verifies the published
manifest against the registered object and database seal in the same registry
transaction that reads status. This includes sealed historical manifests in
their original encoding. The field is optional when reading older responses.
Unsealed runs retain the existing status error behavior.

The ordinary CLI JSON envelope and partial exit 3 remain unchanged. The fixture
path and any nondefault mock limits must be supplied consistently when reopening.
No command accepts arbitrary provider request JSON. `run live`/bulk entry points
keep their existing mode gates; they do not become native-batch entry points.

`export_batch_provenance` publishes `results.jsonl`, `results.csv`, `results_r.csv`
and `jobs`, `members`, `operations`, `controls` companions in JSONL and JSON-cell
CSV. One read transaction freezes event/result/fact high-water marks, operation
and member counts and source-manifest hash for all files. Artifacts are published
before the bundle manifest; an interrupted publication exposes no partial bundle.
Reopening an explicit bundle ID verifies its original artifacts and never
rewrites that cut. The current run can independently require recovery. Read CSV
companion columns as characters and decode every cell with jsonlite; this
preserves nulls, nested vectors and leading-zero IDs.

### Verify a saved OpenAI Batch audit

`judgmentllm results provenance --run RUN --store STORE --bundle-id BUNDLE_ID --json`
and `export_batch_provenance(RUN, store=STORE, bundle_id=BUNDLE_ID)` reopen the
saved V2 cut in the original sealed run store. Use the `bundle_id` from the
published audit manifest. The reader verifies the seal and registered
companions, links every member to its original shard, request and attempt, and
checks the corresponding submission, observation and result IDs at the cut.
The bundle's immutable registration event attests that its event and fact
watermarks came from the same snapshot. Each watermark is rechecked under the
registry write lock before publication. If the registry advances during export,
retry the export to publish a fresh cut.
A terminal-conflict fact must belong to a submission with accepted create
evidence before that fact. Unresolved members keep null evidence, and work
committed after the cut stays outside it. A successful reopen returns the
existing V2 shape. An identity mismatch fails the command.

Earlier V2 publications lack this snapshot attestation and fail named
verification. Publish a fresh audit for the current snapshot. Shared diagnostic
bytes provide no evidence of an individual conflict's timing.

Use `results export` for ordinary result access, and omit `--bundle-id` to
publish a new provenance cut. Verification is read-only and offline. Keep
the original store with the companions for later proof.

For an already published ordinary OpenAI Responses rubric V2 audit, backend
code can call `export_batch_audit` with the original run ID, store, explicit
bundle ID and a private `scratch_directory` outside the store. This selects
the bounded named-audit path. Use `audit_lines` with the returned companion
commitment and consume through EOF before using the records. This scope
covers reopening the named audit without the settled-cut or standalone
create-proof readers.

Read `results.jsonl` status as the **recorded outcome** at the cut. Join it
to `members.jsonl` by the original run, request and attempt IDs. Keep the
member observation and the projected create receipt in `operations.jsonl`
as separate evidence, linked through the original submission and shard.
One response receipt can underlie both a complete and an invalid rubric row.
An intent with a null create receipt leaves acceptance unresolved, and a
member with null evidence and no results has no recorded outcome at that cut.
The audit checks local registration, bytes and links. The normalized status
and its digest alone provide no independent proof of a provider failure.

### Save and reopen a settled direct rubric Batch audit

Add `--publish-settled-cut` to ordinary OpenAI Responses or Anthropic Messages
rubric `batch collect` with the saved `--expected-create-proof-sha256`.
Successful settled collection returns `data.settled_cut`. A partial pass
omits it, even if all result rows are already present. The first successful
publication registers one cut after the accepted job's sources are settled.
Subsequent opted-in collection returns the same registered cut.

Save the returned cut with the original run store. Reopen it with
`results provenance --run RUN --store STORE --bundle-id BUNDLE_ID
--settled-audit-sha256 AUDIT_MANIFEST_SHA256 --json`. Both values come from
`data.settled_cut`. The reader verifies the original receipt and the
settlement registration for that exact audit before returning the named
audit and `data.settled_cut`. Historical selection continues to use
`--bundle-id` alone. The envelope's `run_status` reports the current run.

### Prepared comparative occurrence crosswalk

`judgmentllm batch crosswalk --run RUN --store STORE --json` and
`get_batch_crosswalk(RUN, store=STORE)` read the version-1 [occurrence
crosswalk](data-contracts.md#prepared-batch-occurrence-crosswalk) from one local
registry snapshot. The reader verifies the run seal, the indexed occurrence
order and the prepared Batch membership. Each registered shard ID and ordinal
must match its preparation receipt. A mismatch fails with an integrity error.
The crosswalk supports sealed pairwise Batch preparations, including Gemini's
offline preparation format. It works at zero results in either capture mode and
needs only the store. It opens neither original inputs nor a provider client.

A retry contributes a row when its child shard and member are registered. If
an interruption leaves only a saved attempt, the crosswalk still returns the
original member rows. Recovery that commits the child adds one row for that
attempt, with the same occurrence, task, request and presentation.

Add `--file` or call `export_batch_crosswalk` to publish those rows as a
content-addressed JSONL artifact with a [small control descriptor](data-contracts.md#file-backed-batch-occurrence-crosswalk).
Select an existing audit with `--bundle-id` when importing its results.
Offline-only preparations without a saved audit support the current
membership view.

The file writer stages rows incrementally. Verification retains SQLite
pages, one shard's prepared members (up to the sealed shard member limit),
and individual JSONL records. With an active WAL, read-only inspection may
copy the SQLite registry and WAL to temporary disk for a preserved snapshot.
A named cut also runs the existing audit verification checks. For OpenAI
audits, this regenerates the normalized results companions one at a time
in the system temporary directory before crosswalk staging. Allow disk
space for the largest regenerated results file (JSONL, CSV or R CSV).
Verification checks the regenerated bytes after writing each file.
Crosswalk staging needs disk space for a complete crosswalk in the run
directory. The control response size is independent of row count and
includes the run ID and local artifact path.

### Read an already published comparative result cut

Use [`batch result-cut`](cli-spec.md#verify-a-comparative-batch-result-cut) or
`get_batch_result_cut` with the exact bundle ID and the reviewed installed
reader payload digest. These use the canonical named-audit verifier and
stream the sealed membership to derive the exact expected crosswalk digest,
length and row count. They verify the existing file at that identity. Missing
or mismatched audit evidence, missing or damaged crosswalk files, and absent
or mismatched installed build identity fail the handoff. Results and
companions remain in their original files. Verification can use temporary
disk for a preserved registry snapshot and the existing OpenAI audit checks.
The handoff checks scratch directory candidates by filesystem metadata before
creating a temporary file. The chosen directory is outside the execution
store and is passed explicitly to both the registry snapshot and audit
verification. A configured temporary directory inside the execution store
causes the command to fail.

The reader checks regular-file type and committed length before reading
retained artifacts. It checks companion lengths and locations against their
registry entries before scanning bytes. The fixed run manifest is checked
against its sealed registration before parsing. The named audit reference
must fit within 4 MiB and match a registered object before parsing. The
handoff bounds parsed metadata files and audit JSONL records at 4 MiB, and
quoted audit CSV records at 8 MiB. Whole companion files and crosswalks
are verified incrementally.
For OpenAI audits, the handoff checks the registered JSON media type and
canonical byte length of control receipts and operation intents before
verifying their retained bytes.

If the file is absent, `batch crosswalk --file --destination DIRECTORY`
with the same explicit bundle ID can stage and publish the exact JSONL in a
separate researcher-owned directory. Pass that directory as `--crosswalk-store`
when verifying. The explicit export uses immutable content-addressed
publication. Repeating it can reuse an identical object, and conflicting
bytes at the target path cause an error. Both operations read the original
registry and audit evidence without writing to the execution store. Use
temporary storage outside that store for verification scratch.

### Wait for accepted jobs

`batch collect --wait` and `collect_batch(..., wait=True)` (also
`acollect_batch`) poll already accepted jobs and collect their admitted results
under one owner lock. The waiter checks for ready sources before each polling
round and ends polling as soon as a job first becomes terminal or its read
reveals another source role. It processes at most one present source per
invocation, including a present empty file. The wait interval must be positive
and defaults to 1 second. `--max-polls` defaults to 30 for wait and accepts lower
positive limits. The deadline defaults to 30 seconds. Existing row, source
size, I/O and privacy limits apply throughout the invocation.

The monotonic deadline starts when the collection service enters, before
opening the run. It applies both at dispatch and when each read returns.
A response from the last admitted step can settle its proof if it arrives in
time. Late status, EOF and final metadata cannot advance durable proof. The
waiter drains and closes owned reads before releasing the lock, so cleanup may
outlast the deadline. Caller cancellation propagates after cleanup, including
when closing the reader raises an I/O error.

The short waiter uses verified, already projected job acceptance and the existing
status and source readers. It rejects scientific retry arguments. It skips
operation reconciliation, interrupted stop replay, submission, cancellation and
retry recovery. The durable writes are read evidence and its local projections.
An unfinished acceptance, unknown source, pending EOF, missing member outcome
or local timeout returns partial with exit 3. A provider terminal failure can
still leave member outcomes missing. A durable integrity or collection failure
returns exit 1 even when other work remains pending. A later invocation uses
the original job IDs, source bindings and cursors.

The existing OpenAI reserve includes steps spent polling earlier in the wait.
An unfit source stays pending before content admission. An already recorded
admission remains part of that source's durable no-progress limit.

Each adapter must bind status and sources to the original accepted handle and
identify present, authoritatively absent and unknown sources. It must prove
present sources with retained, associated EOF evidence before declaring local
settlement. The mock uses indexed streams, including real EOF for empty
streams. OpenAI uses screened terminal status and Files bindings. A supplied
file ID or explicit null establishes that role independently, including on
ordinary status refresh. An omitted role stays unknown unless earlier evidence
already established it. A later read of the same accepted terminal job can
resolve unknown roles while retaining the earlier verified bindings. A legacy
null with no recorded authority stays unknown. An OpenAI file requires a
retained cursor backed by the accepted source binding, the actual byte count,
iterator EOF and final matching metadata. A hash-only cursor fails integrity
verification.

When the reviewed Anthropic adapter from #84 is available on the integration
base, add its reserve regression with poll steps consumed before collection.
Prove that an unfit read remains pending before content admission and a fresh
wait recovers the same accepted source with adequate bounds.

### Extended collection wait

`batch collect --wait --wait-seconds 86400` (Python `collect_batch(...,
wait=True, wait_seconds=86400)` or `acollect_batch`) repeats the existing
accepted-job wait in bounded passes. The optional overall duration is positive
and at most 24 hours, measured by a monotonic clock from service entry.
The ordinary pass deadline and maximum explicit `--deadline-seconds` for
extended wait are 30 seconds. The default permits a longer bounded pass for
[ordinary OpenAI original output replay](#ordinary-openai-responses-original-waves).
The overall deadline can shorten any pass. Extended wait uses a single polling
round and at most one present source in each pass and keeps the native
30-round validation ceiling. A round may poll multiple
eligible jobs. Each pass closes its readers and releases ownership before the
next idle interval of at least 30 seconds.
Use a larger `--poll-interval-seconds` for a slower cadence.

The first owned pass fixes the job scope to the original run and the eligible
verified create receipts. On mock and OpenAI, a saved create acknowledgment
can project acceptance locally before that scope is fixed. A missing receipt
leaves its operation unresolved with no provider request for that job.
Conflicting evidence fails before a provider call. Each later pass reopens
the same run and checks the original receipts. A retry or other job accepted
while the waiter is idle needs a separate invocation. Source identities,
cursors, row and I/O limits, and durable no-progress accounting apply on
every pass.

| Route | Extended wait and offline evidence |
| --- | --- |
| Mock synthetic (V12) | Public synthetic route. Tests cover receipt-only recovery, fixed scope across an idle retry, row progress, lock release, interruption and the 24-hour ceiling with a virtual clock. |
| OpenAI Responses, cache OFF (V13) | Public waiter uses the original job and Files bindings. Synthetic tests cover retained, missing and conflicting create receipts, status failures and fresh-process recovery after interruption during collection. |
| OpenAI Chat Completions, cache OFF (V13) | Public waiter uses Chat's own job and Files bindings. A synthetic test sets both timing controls and resolves an initially unknown source role through verified EOF. |
| Sealed OpenAI Responses study (V13) | Requires the original Linux owner approval, exact seal and approved bearer. Each pass retains the 30-second, 30-round, 1,024-step and 128-row caps. Approval expiry also caps the overall wait and is checked before every forward. Synthetic evidence covers the earlier expiry cutoff. |
| Anthropic Messages (V14) | Ordinary public collection is available for the supported direct rubric and bounded Haiku/Sonnet comparative scopes. The waiter checks the original committed create receipt and uses the original credential. The separate private installed Linux study fixture also checks the receipt on every pass; its approval expiry caps each pass and the overall wait. Synthetic ledgers record one create. Other scopes remain gated. |
| Gemini Developer `generateContent` (V16) | The Linux pinned-key route rechecks the original grant and named create receipt each pass. Secret Service lookup is bounded by the remaining pass and overall time, with a ten-second ceiling. Synthetic tests cover pending-to-complete collection, the lookup deadline, row-limited progress and EOF with an unresolved member. Unadmitted V16 controls remain gated. |
| Gemini Developer (V15) | Offline preparation and inspection only. |
| OpenAI Responses explicit cache (V13, cache policy 3) | Offline preparation and inspection only. Remote controls remain gated. |
| Vertex, Together and Decisions endpoints | No native collector in this revision. |

The Gemini keyring grant has no wall-clock expiry field.

The scheduler stops on settlement, missing actionable accepted work, a
terminal job failure or cancellation, an interrupted read, an unfit collection
budget, or the overall deadline. Durable collection failures and invalid
approvals keep their existing diagnostics. Exhausting the last source with
missing members returns partial immediately. A row-limited pass may idle
when a subsequent pass can advance its cursor. Proven evidence survives a
partial or interrupted invocation. The owner lock stays with an active pass
through reader cleanup, which may finish after a deadline.
[CLI flags and exit codes](cli-spec.md#extended-native-batch-collection)

### Collection progress

The optional Python `progress` callback on `collect_batch` and `acollect_batch`
receives typed `BatchProgressEventV1` snapshots. It runs on the collection
event loop and should return promptly. The CLI uses a best-effort pipe writer.
The managed reporter takes one local snapshot under the original owner's
checked scope. It tracks acquisition bytes in the existing source reader and
adds physical results only after checked durable commits. It uses a monotonic
timer and the job status summaries from normal passes. The reporter schedules
no provider work. The waiter uses the same polling cadence, accepted receipt
scope, deadline and approval checks with or without reporting.
[Frame contract](cli-spec.md#batch-collection-progress)

### Preparation progress

For a fresh managed CLI project slot, preparation first validates frozen input
with the native Batch compiler. It rechecks the destination and input
generations during final staging before committing the reservation. A detected
input change during staging leaves the slot available for a corrected prepare.
Once reserved, continue or inspect the same original so that its saved
preparation and recovery evidence stays attached to the run.

The two R clients use the same compiler to acquire a fresh project slot.
The project lookup distinguishes fresh locations from existing reservations,
including pending originals. A fresh lookup returns a selection tied to the
observed parent, project and authority generation. The backend rechecks that
selection, the authored files and the pair schedule during admission. The
client writes its normal private receipt and prepares the admitted run
identifier. The final compiler verifies the bound content, options and file
generations before sealing while preserving the original configuration
and source paths in the manifest.

If preparation stops after the roster commit, continue with the saved
original. A newly created public project directory can be published
exclusively from its recorded identity. A conflicting directory stops
recovery. A retry can discard private compiler scratch from an exited
process and uncommitted staging for the same slot. Intentional standalone
reservations still use their existing recovery path.

`prepare_batch(..., progress=callback)` uses the same typed advisory frames.
The synchronous callback should return promptly. The service emits a fixed
sequence of local phase transitions, and `prepared` follows the durable seal
and existing status read. The callback runs without a timer, extra status read,
or provider work. Exceptions from observers are ignored.
[Preparation frame contract](cli-spec.md#batch-preparation-progress)

## Contract-first acceptance

| Boundary | Required synthetic evidence |
| --- | --- |
| Death and receipt recovery | Intent; forward before ACK; receipt before SQL; SQL before projection; member receipt/observation; during atomic grouped results; results before cursor; cursor; retry attempt before child shard |
| Stop and late discovery | Lost create ACK → stop/cancel-all with no known job → fresh process discovers same job → exactly one eligible cancel; ambiguous cancel remains unresolved without redelivery |
| Terminal two-row case | Terminal job first, then one proven success with 7 input/3 output tokens and one explicitly cancelled sibling; fresh-process partial collection/replay retains both identities/outcomes and usage once; missing sibling variant stays unresolved |
| Other returned evidence | Reordered output, error-only, idempotent duplicates, conflicting terminal/member evidence, bounded chunks/records/cursors and slow I/O |
| Negative gates and privacy | Wrong mode/route/cache/tier rejected before service/auth/network; full/minimal safe-original/derivative/withheld scans include WAL, staging and temp files and prohibited hashes |
| Compatibility and exports | Genuine historical schemas; no migration; exact parent/task crosswalk; one-cut partial/full exports; immutable prior bundle and null unknown cost |
| Separate processes and R | Source-process OS correctness separately from installed acceptance; actual R/jsonlite independently reads Python-generated files |

The installed CLI acceptance test is R-driven. Outside the
checkout, it launches installed separate CLI processes for prepare, submit,
status, partial collect, resume, recovery and export. R checks process exits,
single stdout envelopes, stderr diagnostics, artifacts, both retention modes,
late cancellation and original/presented pair identities. The wrapper uses the
[installed gate deadline](r-interoperability.md#subphase-5-installed-cli-lifecycle-acceptance).
Run this test for affected Batch contracts and check process correctness on
the relevant native OS.
The installed driver reuses `check_batch_audit` from the standalone R consumer for
actual canonical and R CSV contents, compares complete member/evidence records on
replay, and requires unknown sibling usage to remain NULL, including output counts.

Run Standard verification, strict R and the affected native process, resource,
durability and installed package tests. Preserve resource isolation, cleanup,
memory bounds and fixture deadlines. Paid tests, registry promotion and
publication require separate authorization.


## Anthropic Messages Batch (M5 PR4)

The offline route accepts V3 `anthropic/messages` with `batch_native`, cache
`off` and non-strict `text` or `auto` output. It uses locally validated text
for rubric, grouped traits and pairwise work. Tier, account, bulk-live,
and sampling overrides fail locally. The Sonnet 4.6
output-token bound is 128,000. Unknown models can be
sealed offline with unknown serving capability. The route checks actual and
loaded Anthropic 2.3.0 and HTTPX2 2.16.0 before constructing any client.
Explicit native output is available for offline rubric and comparative preparation on
`claude-haiku-5-5` and `claude-sonnet-5-5`. The sealed Messages body carries
`output_config.format` with a JSON Schema projection. Each frozen run binds
one model, and local validation still applies to keyed result rows.
The two exact native models can also prepare an offline explicit-cache
candidate with ordered semantic markers and a five-minute or one-hour
lifetime. Its remote controls remain unavailable pending separate
qualification. See [prompt caching](prompt-caching.md#anthropic-messages-native-batch-preparation).
See the
[study preparation settings](anthropic.md#native-message-batches).
On those exact native scopes, preparation can seal adaptive thinking controls
and the three rubric explanation layouts. Both private submit paths
retain their original scope of omitted reasoning and native output ordered
together. [Anthropic Batch reasoning](reasoning-controls.md#anthropic-messages-native-batch-preparation-114-112)

The managed original-wave rubric route can carry either separated explanation
layout at provider-default reasoning with cache off. For a native comparative
request on Haiku 5.5 or Sonnet 5.5, the exact cache-off contract also admits
the model's documented lowest-thinking mode. Haiku uses
`thinking.type: disabled` and Sonnet uses `thinking.type: between_tools`.
Sonnet's setting avoids up-front thinking and can still reason between tool
calls. The comparative configuration has no tools. The exact installed SDK,
closed winner schema and durable original-wave authority still govern these
requests. This describes wire behavior. Live service and billing evidence
remain separately scoped.

Public remote controls are available for the
[ordinary Haiku rubric scope](#ordinary-haiku-submission-and-collection),
[ordinary Sonnet rubric scope](#ordinary-sonnet-submission-and-collection) and
[ordinary comparative scope](#ordinary-comparative-submission-and-collection).
Other V14 scopes support local preparation, status, stop and exports.
Both V14 resume entry points inspect the registry without changing its files,
including when the original SHM is absent. Dispatch checks the registry's
immutable provider identity against a private snapshot that can tolerate an
verified WAL append. A checkpoint that invalidates the snapshot triggers one
fresh dispatch probe. V12 and V13 controls then use SQLite's usual concurrent
committed reader for preflight.

Each member uses an opaque deterministic `custom_id` and the exact rendered
Messages body. The adapter seals `stream=false`, `service_tier=standard_only`
and the requested `max_tokens` or adapter default 4096. Initial and explicit
scientific retry shards use the same deterministic framing, a JSON object with
a `requests` array. The complete POST body is limited to 1,000 members and
16 MiB. Manifest 14, prepared request 11, output commitment 5 and audit 3
are additive. SQLite 4, the normalized schema-one files and the 11 audit
companions retain their existing layouts.

### Anthropic Messages native comparative preparation

Start with the [#39 comparative configs](../examples/study-native/sources/cj/README.md).
Select `execution.mode: batch_native`, `prompt.structured_output: native`
and `prompt.native_mechanism: anthropic.messages.output_config.format`.
Keep independent grouping, cache OFF and output ordered together, with ties
and explanations disabled. Omit tier, account and sampling. Use the archived
2,048 output cap and omit reasoning to reproduce the original study payload.
Offline reasoning contrasts change only the requested control and its
commitments. The criteria, winner-only schema and occurrence orientation
stay fixed.

`batch prepare` seals one keyed Messages request per occurrence. `batch crosswalk`
exposes its original and presented order and initial attempt before collection.
The closed native schema supplies only `winner_id` with alias `essay_01` or
`essay_02`. Local validation rejects duplicate keys, unknown aliases and extra
fields. The recorded presentation resolves a valid alias to the supplied winner.
Probability and confidence fields remain separately unknown. A truncation or
unsupported Messages completion leaves the winner missing and retains any
attributable usage once per physical member.

V14 seals this scope with `native_comparative: true`. The installed synthetic
study fixture binds one approval and the original create receipt to that seal.
For both study models, a bounded `batch collect --wait --wait-seconds` projects
the retained receipt and saves a partial cut. A fresh `batch resume` reads the
same job and source, with one original create recorded in the synthetic ledger.
A missing result at EOF leaves its member unresolved. Every screened `succeeded`
row, including a repeated member, must report the sealed model and claim a
Messages response ID associated only with that member key. A wrong model or a
cross-member ID claim fails the source as a conflict before retaining the row
or counting usage. A comparative dispute commits its screened identity in the
cursor so replay must reconstruct the same ID claims before admitting later
rows or projecting a member receipt saved ahead of a nonempty prefix. With an
empty prefix, the first valid full-capture receipt can project its result and
usage locally before the stream reopens. Cursor advancement still requires
the stream. Older unfinished comparative prefixes containing a dispute fail
closed on replay because they lack that commitment. The committed prefix
remains available for audit.
[Private installed CLI and R checks](../tests/test_anthropic_comparative_batch_cli.py)

### Submission, cancellation and recovery

The sealed body goes directly to `POST /v1/messages/batches`. There is no upload
step. The durable journal precedes each mutation. Create and remote cancel
each have one eligible POST for the original intent. A stored acceptance
receipt can repair the SQLite projection after process death. The create receipt
pins the job ID and creation and expiry timestamps before the first status read.
An accepted job ID belongs to one shard in the run. Listing does not
expose an exact correlation for a lost create receipt. Missing or ambiguous
acceptance stays unresolved, even after a rejection or interruption. A GET of
the same accepted job can show cancellation at the job level. That observation
has separate provenance from a POST acknowledgment and never assigns outcomes
to individual members. Explicit scientific retry uses the existing selection
and attempt cap after physical work is resolved.

The private study fixture exercises one-time local approval for a single V14
native rubric or comparative shard on `claude-haiku-5-5` or `claude-sonnet-5-5`.
Under the executor lock in a private Linux store, approval checks the exact manifest
SHA-256 and unchanged originals before selecting a synthetic credential using
`provider=anthropic`. It records the issuer's absolute expiry normalized to UTC,
a private nonce and a keyed verifier for the selected item, key and routing.
The immutable carrier and its registry registration commit to that approval.
Both must be present before submit.
The durable create intent consumes approval, including on interruption before
forwarding. The submitting owner commits a private binding of the carrier, exact
intent and screened acknowledgment before publishing the named receipt.
Fresh-process recovery checks that committed binding and the original named
receipt before resolving the original credential. A consumed submit or stopped
run needs no credential lookup. If the original create has no receipt and
acceptance is still unknown, recovery returns partial without resolving a
credential. A projected acceptance needs its named receipt to reopen for
study collection. Each extended wait pass checks the same manifest and exact
named receipt pinned on the first pass before resolving the credential again.
Remote controls require the original approval expiry. An expired approval
blocks lookup and further forwards, and an earlier expiry cuts short the pass
and the idle interval. Earlier approvals without an expiry remain local evidence.

The installed study CLI exercises this binding with the locked SDK and
MockTransport. Its local fixture policy binds one job, exact provider,
endpoint and model, routing, local capture, request count and body bytes,
explicit per-member output tokens, result record and aggregate source bytes,
and approved versus independently bounded spend and provider retention. The
scope digest commits to this policy, so a changed policy cannot admit an
existing approval. The byte limits also bound the actual framed result
transfer and ingestion. The fixture omits the workspace header when the
approved credential supplies scope. A workspace-header grant uses the exact
approved workspace ID in memory. The create receipt authorizes bounded
`collect`, `collect --wait`, and recovery-only `resume`.
[Installed CLI contract](cli-spec.md#anthropic-messages-batch-study-admission)

To verify a locally built wheel, set `JUDGMENTLLM_TEST_WHEEL_PYTHON` to the
interpreter in its non-editable installation and run
`tests/test_anthropic_study_batch_cli.py`. The fixture starts the installed
console from fresh processes outside the checkout and uses a separate
synthetic service ledger. The R cases require actual Rscript and jsonlite.

Delegated production dispatch remains closed. A delegated production decision needs an independent
Batch-specific issuer that can attest the exact selected item's account and
routing, both models' eligibility for native output in Messages Batch, a price
and input/output accounting basis for the approved single-job spend ceiling,
and the framed output and provider retention bounds under that account.
It must explicitly authorize the single create and receipt-backed reads.
The study's synchronous pilot consent, a provider-only credential lookup,
or a Batch processing expiry timestamp supplies none of this authority.

### Ordinary Haiku submission and collection

An explicit `batch submit` or `submit_batch()` can send one V14 direct rubric
shard on `claude-haiku-5-5` with up to 128 Messages members and a 100,000-byte
sealed body. Use grouped or independent scoring, native
`anthropic.messages.output_config.format`, cache `off`, and an explicit
`generation.max_output_tokens` of at most 8,192 per member. Rubrics with
explanations support `together`, `scores_first` and `explanations_first`. The
sealed prompt and schema retain the requested order, original labels, scored
exemplars and rationales. The supported Batch reasoning settings are `low`,
`medium`, `high`, `xhigh` or `max` effort, and `adaptive` mode. Either field
may be supplied on its own. Explicit `medium` and `adaptive` are distinct from
omitting those fields.

The 8,192-token ceiling covers the original grouped explanation budget and
the existing grouped rubric reasoning contrast. Messages receives the exact
cap chosen for each request. The original independent score-only request with
reasoning omitted and at most 2,048 output tokens keeps its existing receipt
and replay contract.
Anthropic's reported output tokens include thinking when present. A separate
reasoning count stays unknown, and an output-limit response stays on the
original attempt. The route uses the pinned SDK and API version at
`api.anthropic.com` with a workspace-scoped `ANTHROPIC_API_KEY`.
The existing guarded transport omits the workspace header and disables retries
and redirects. [Claude key scope](https://platform.claude.com/docs/en/manage-claude/api-keys#select-a-workspace), [structured output compatibility](https://platform.claude.com/docs/en/build-with-claude/structured-outputs#feature-compatibility)

When `ANTHROPIC_API_KEY` is absent, expanded Haiku scopes without an ordinary
sender binding can use the historical synthetic transport through private
fixture admission. An ordinary sender binding keeps recovery on the original
public route.

One SQLite transaction commits the private sender binding, create intent and
submission journal before the POST. An interruption before this commit leaves
the initial submit available. After commit, uncertainty blocks a second send.
After screening the acknowledgment, the executor commits the exact receipt bytes
with their binding to that sender and intent. A matching binding reference can
survive a rollback of its SQLite registration. With no named receipt or
projected acceptance, the ordinary controls report exit 3 and leave the original
create unresolved. If the process stops after registration commits and before
the named receipt is published, recovery uses the committed bytes. Repeating
submit can return the bound original job and timestamps using just the store. A receipt
without its valid binding cannot authorize recovery. Earlier ordinary preview
stores without this evidence remain available for local inspection. Status
refresh, collect and recovery-only resume
use the same credential and the pinned job and result source. The expanded
rubric scope uses the Sonnet collector's model and Messages response-ID
bindings and counts usage once per physical member. Each pass keeps the
existing screening, keyed member accounting and EOF checks with a 64 KiB
framed record limit and an inclusive 8 MiB source limit. This source
ceiling covers one maximum-size frame per member of the current 128-member
direct rubric pilot. Extra frames count toward the same ceiling. The
100,000-byte sealed POST bound applies separately to input. The collector
reserves 578 I/O steps and 17 MiB after the hidden metadata GET using the
same 8 MiB ceiling as the reader and offline planner. The 30-second, 1,024-I/O-step,
30-poll and 128-row ceilings bound each invocation. These limits constrain
local work and transport. Anthropic documents a 29-day Batch result availability
window and excludes Message Batches from zero data retention.
[Claude Batch retention](https://platform.claude.com/docs/en/build-with-claude/batch-processing)

Remote cancellation, scientific retry and frozen-snapshot execution are
unsupported. Installed synthetic tests exercise the bounded direct layouts,
original receipt recovery and the historical #39 condition against its #140
reference payload. Exact-scope serving, returned property order and billing
require separate provider evidence.
[CLI contract](cli-spec.md#ordinary-haiku-messages-batch) ·
[Installed CLI and R checks](../tests/test_anthropic_ordinary_sonnet_batch.py)

### Ordinary Sonnet submission and collection

The single-job proof covers one original V14 shard for direct rubric scoring on
`claude-sonnet-5-5`, with up to 128 Messages members and a 100,000-byte sealed
body. Select cache `off`, native `anthropic.messages.output_config.format`, and
an explicit `generation.max_output_tokens` of at most 8,192 per member. Both
independent and grouped rubric scoring support the prepared explanation layouts
and reasoning controls. The sealed body preserves requested values and omissions.
When reopening a full-capture seal, the original retained prompt preserves the
order of keys in exemplar mappings.
The exact V14 Messages endpoint, Standard-only wire tier, SDK and API versions
apply. Text-schema preparations stay local.

Submit, status refresh, collect and resume use the same create, receipt, key
and invocation bounds as [ordinary Haiku](#ordinary-haiku-submission-and-collection).
The collector binds successful rows to the sealed Sonnet model and their original
member keys and Messages response IDs. A lost acknowledgment without a committed
receipt remains unresolved. The public controls recover the committed receipt and
collect the original job across processes. This scope excludes remote cancel,
scientific retries and frozen-snapshot execution. The direct rubric byte
envelope applies to this route as well. It governs streaming reads, while
the source ID still binds the original seal, shard and submission. The
create proof and member receipts keep their original commitments. Replay
rereads the prefix using the existing screened canonical member evidence.
An existing terminal `source_limit` record remains terminal. Named audit
cuts and committed outcomes remain available for local reopening.

A 50-member installed synthetic check collects a 1,070,140-byte unpadded
source after a row-quota pause. It verifies the original proof and one
usage observation per member. This establishes an offline replay case.
Fragmentation and deadlines still bound each invocation, and completion
requires observed EOF and matching terminal evidence.

The installed offline witness covers a #39 grouped 12-trait request with two
scored exemplars, a rationale, explicit `high`/`adaptive` reasoning and
`explanations_first`, and an independent score-only request with omitted reasoning
and a 2,048-token cap. It checks the bytes of the forwarded prompt and schema,
the original receipt and the keyed scores and usage after collection resumes.
Provider serving, returned explanation order and billing require separate live
evidence. [Installed CLI and R checks](../tests/test_anthropic_ordinary_sonnet_batch.py)

### Ordinary comparative submission and collection

The single-job proof covers one original V14 native comparative shard on
`claude-haiku-5-5` or `claude-sonnet-5-5`. Prepare independent forced choices
with the [native winner schema](#anthropic-messages-native-comparative-preparation),
cache off and an explicit output cap of at most 2,048 tokens per member. The
shard must contain 1–27 members and at most 100,000 request bytes. The member
limit covers the 13 archived criteria in both orientations plus one repeat.
The request preserves omitted reasoning and the validated explicit effort
and adaptive settings exactly as sealed.

One explicit submit checks the original config and sources before resolving
the workspace-scoped `ANTHROPIC_API_KEY`. It uses the same atomic sender
binding, create journal and committed acknowledgment as the
[ordinary Haiku rubric path](#ordinary-haiku-submission-and-collection).
Use `batch create-proof` to read the original receipt after a lost submit
reply. With no committed acknowledgment, acceptance stays unresolved.
Refresh, collect and resume use the original key and the pinned job and source.
The invocation bounds and 64 KiB framed record limit match the ordinary rubric
paths. The native comparative reader accepts up to 1,769,472 source bytes
inclusive, enough for one maximum-size frame per member at the current
27-member pilot bound. Headers or streaming bytes over that ceiling cause a
durable `source_limit` failure. Extra frames count toward the same ceiling.
The sealed input and output-token caps alone do not establish framed result
size. This envelope describes local synthetic evidence for one job.
Remote cancel, scientific retry and frozen-snapshot execution are outside this
scope.

The collector reserves 174 I/O steps and twice the source ceiling plus 1 MiB
in the invocation byte budget after the SDK's hidden metadata GET. Both
checks use the effective reader ceiling. A budget too small for that reserve
pauses before forwarding the content GET. Transport fragmentation still
consumes actual steps. A row quota can pause a collection, and resume rereads
from byte zero to verify the committed prefix. Completion requires observed
EOF, checked terminal metadata and accounted membership. It cannot be inferred
from the number of accepted rows or the declared source length.

Collection uses the comparative model, member and Messages response-ID bindings
described above. It retains the established usage and result evidence once
per accepted physical member. Use a named audit and its file-backed crosswalk
to verify a partial or settled result cut. The installed offline Haiku fixture
checks the byte identity of retained `screened_anthropic_batch_row_v1` records,
the exact binary outcomes in the R CSV, and the per-response usage joins before
and after resume. Thinking blocks and signatures are omitted from screened
records. The screened v1 shape omits `stop_reason`, keeping existing receipt
and cursor hashes valid. The raw byte ceiling counts data before screening in
both capture modes. Full capture can retain screened member rows and eligible
control bodies. Eligible original member bytes supply a digest and length in
both modes. Minimal capture keeps typed evidence and permitted digests.
Neither mode needs a raw source spool. Replays cost another bounded read of
the prefix. A higher ceiling permits more transport work and may allow more
screened rows to be stored before interruption.
The synthetic transport fixture materializes its framed rows and establishes
no production RSS or throughput bound.
Serving, account eligibility and billing still require
separate qualification.
[CLI lifecycle](cli-spec.md#ordinary-anthropic-comparative-messages-batch) ·
[Installed CLI and R checks](../tests/test_anthropic_ordinary_comparative_batch.py)

### Offline ordinary create verification

The ordinary Haiku and Sonnet rubric and bounded native comparative paths
share the sender, intent, sealed shard and committed acknowledgment verifier.
The proof reads one original shard and its single create operation using a
file-preserving registry snapshot and verifies one matching retained sender.
A committed receipt can supply proof before publication of its named
reference or projection of acceptance. Earlier digest-only bindings can supply
proof when the original named receipt is retained and matches the committed
binding. The credential-free reader uses local control metadata, including the
private commitment to the original sender, and leaves the original evidence
and acceptance projection in place.

When a caller supplies the saved commitment for collection, the owned
collection session reopens the original create evidence and pins its job
before checking SDK availability or resolving credentials. Status and results
reads use that verified identity. A lost acknowledgment still cannot authorize
another create. Audit version 3 continues to reopen by explicit bundle ID.
[CLI proof contract](cli-spec.md#original-anthropic-batch-create-proof)

For ordinary rubric Batch, [`batch rubric-schedule`](cli-spec.md#verify-an-original-rubric-batch-schedule)
verifies the named V3 audit against the original create receipt, the sealed
shard and its ordered members. It checks the event and fact watermarks against
the original job projection and artifact registrations, and compares the
three normalized result companions with the registry projection at the cut.
Both capture modes retain the metadata needed
to recover planned tasks, including tasks without result rows. An earlier
digest-only create binding requires the original named receipt bytes to prove
acceptance. The original prompts and input data are unnecessary for this read.

### Haiku local keyring approval fixture

The private issuer seam for #114/#140 also accepts a distinct one-job policy
for one independently scored, score-only native rubric row on
`claude-haiku-5-5`. The policy commits the reviewed installation's wheel SHA-256,
the exact V14 seal and its sole shard, the reviewed private store identity,
and 2,048 or fewer explicit output tokens. The issuer's keyed commitment
includes the store identity, derived from the resolved path and the device and
inode of both the store directory and its registry. A store mismatch stops
approval or continuation before secret resolution. The create allowance applies
to that exact store and seal. The owner-controlled install must record the
local wheel's SHA-256 in its installer metadata. The installed test compares
it with the independently hashed wheel. This check assumes an intact
installation controlled by its owner.

The proposed owner action is to approve that exact fresh seal and authorize
one create followed by receipt-backed reads until a specified absolute expiry.
The private issuer must supply independent current account and native Batch
eligibility evidence for the original Secret Service item and credential,
along with reviewed input-token, price and retention evidence. The synthetic
issuer binds these evidence digests and limits to a keyed commitment over the
exact seal, UTC expiry and pre-reviewed item metadata. The in-process resolver
checks the original bus, unique service owner, item path and creation time
before obtaining the secret through the existing bounded encrypted exchange.
It verifies the selected key against the reviewed commitment and the original
local approval. Credential-scoped routing omits the workspace header and needs
no workspace identifier. The item identity and key stay out of CLI arguments
and audit exports.

The policy checks its conservative spend bound against the approved ceiling
using the reviewed billable input limit, output cap and cache-OFF short-context
rates. Request bytes provide a separate transport bound. The issuer also binds
the result record and source limits, retention from creation of up to 29 days
within the approved window, and acceptance of the absence of ZDR. Local
approval checks apply before credential selection and expiry is checked again
before each forward. A missing original receipt leaves uncertain acceptance
unresolved. Policy, credential or receipt changes cannot authorize a new POST.
The normal production issuer remains disabled. The typed policy, synthetic
evidence and implementation approval grant no live activity or budget.

An `ended` response with no URL can become ready. The immutable ready record
pins the sealed shard, accepted create, job ID, creation/expiry/end timestamps,
terminal counts and the job's same-origin `/results` URL. Archive makes an
unread source unavailable. Collection starts at byte zero, verifies the
screened prefix and pins a receipt published just before the cursor to its
original position. Provider outer classifications are counted once per
attributable member, including succeeded responses with invalid assessments.
Unreported usage remains null. A missing member at EOF remains unresolved.

### Collection limits and private diagnostics

The original V14 collector can admit one 8 MiB result stream per invocation.
A framed JSONL record is at
most 1 MiB and delivered blocks are at most 64 KiB. The locked SDK's
context-managed results call first retrieves job metadata. The guarded
transport charges that hidden GET, screens its raw response against a
separate 1 MiB limit and checks the pinned source before the SDK can follow
the URL. The sealed 8 MiB reservation requires 578 steps (64 control steps
plus four per 64 KiB block plus two final steps) and 17 MiB (two source
allowances plus 1 MiB for final metadata) remaining after the hidden GET.
The ordinary routes use the same formula with their effective reader
ceilings. Register the durable debit at the guarded content forward. An invocation
then makes the results GET and, after real EOF, one confirmation GET.
Noncoalescing raw reads charge actual transport advances and bytes.
Partial responses, ranges, multipart responses and ambiguous framing are
rejected before row ingestion. Already buffered bytes are charged before
framing validation. Each row is checked against the invocation budget even
when one transport chunk contains several rows.

Ordinary Haiku and Sonnet direct and comparative collection can continue
after a JSONL frame over 65,536 bytes. The reader discards the frame through
its newline within the same source and invocation budgets, counts it toward
the invocation's row quota, and records `limit_exhausted` at that source
position in the named audit's `controls.jsonl`. It keeps no bytes, content
digest, member attribution or usage for the discarded frame. Affected members
without another verified row remain missing. A discarded tail without a
newline ends collection with `source_framing`. The collector still requires
observed EOF and matching final job metadata before settling a source.

The pilot envelope admits up to 128 members and an 8 MiB result source
for direct jobs. It admits up to 27 members and a
1,769,472-byte result source for comparative jobs. The 100,000-byte encoded
input ceiling applies to both. Each pilot collection pass allows up to
30 seconds, 1,024 I/O steps and 128 result rows. Replay starts at the beginning
of the accepted result source.
The replayed prefix consumes elapsed time, transfer bytes and transport steps
in the current pass. Only newly processed rows count toward its row quota. A
source above its total byte ceiling reports `source_limit`.
[Ordinary original waves](#ordinary-anthropic-messages-original-waves) use
the result and invocation bounds associated with their sealed envelope.

Fragmentation can end an invocation before these upper bounds. Cleanup closes
unread bodies and awaits owned work. Row quotas, a matching length and a stall
after the last row supply no EOF evidence. Valid committed prefix rows and
usage survive interruption. Three admitted attempts without advancing that
source's frontier or verifying EOF terminate collection for that source.

The 1,000-member and token settings are offline input limits. They do not
establish that a result will fit either collector ceiling. A 1,000-member
job with 9 KiB per result already exceeds 8 MiB. Later live admission needs
an independently verified envelope for both framed output size and aggregate
shard size for the exact model and features.

Each physical HTTP call has a private typed header record and, when available,
a completion record linked to it. They bind the call stage to the original
mutation or accepted job and source. A process can recover the header record
after death before the body is read. Full capture can keep eligible job
bodies and sanitized rejection derivatives within the metadata limit.
Minimal capture keeps typed evidence and permitted digests. Unknown fields,
free-form error messages, unsafe IDs, authentication data and remote rows
claiming to be local derivatives cannot acquire an unsafe retained hash.
The protected SDK logging scope covers parsing, streaming and cleanup.
The diagnostic records are independent of the operational receipts and cursor.

Run Standard verification and verify the locked SDK seams, fresh-process
recovery and strict R for changed exports. The installed R gate uses the current
240-second deadline.
Independent review and qualification precede any separately authorized paid
smoke. Its proposed scope is one synthetic Sonnet 4.6 Messages Batch job with
omitted reasoning and one or two identifiable rows. Verify the designated
credential project, endpoint, exact billing and cap, retention and model
scope independently before any activation. The reviewed US$0.056832 estimate
is planning evidence.

#### Member failure evidence

An `errored` Messages Batch member has its original `custom_id` and outer
`provider_result: errored`. The screened v1 row records `provider_error` and
`provider_failure`. The nested error category is unknown in that evidence.
For an admissible row, `invalid_request_error`, `api_error`, an unrecognized
type and a missing type produce the same screened bytes for the same member.
The row and receipt carry no nested error message, provider error request ID,
or raw error digest. Full capture can retain the screened row. Minimal capture
keeps its digest and typed receipt.

Collection screens the provider stream from byte zero on resume. The member
receipt and observation pin the screened row digest, and the cursor uses the
same digest for the committed prefix. Adding even an allowlisted category to
the screened row changes those commitments and causes `source_conflict` when
an existing unfinished run replays that row.
The v1 replay reader also requires the exact canonical row shape. The existing
HTTP completion diagnostic records the error of a physical HTTP call, with no
binding to an individual member in a successful results fetch.

On first admission, the collector can bind `invalid_request_error` as
`invalid_request` or `api_error` as `server_error`. The private version-1
commitment covers the original run, member, attempt, canonical receipt digest
and observation. The registry stores only a hash-only artifact in the owned
observation transaction, between the observation and `response_saved` events.
Absent and unrecognized types remain unclassified. An existing generic receipt
or recovery from a saved receipt cannot acquire a category.

Fresh prefix replay and duplicate handling compare any bound category. A
changed or unavailable category for the attributed member records a durable
private dispute. The original binding survives and subsequent reads withhold its
category. Matching repeats leave a single binding. The generic scientific
results, receipt and cursor still use the existing screened-row contract.
A durable terminal `source_conflict` for the original source also withholds the
category, including when replay omits the row or screening cannot attribute it.
A new registration advances the event watermark for future cuts. Previously
named cuts reopen under their original identities. Eligibility to submit the
same request again requires separate evidence.

Private offline inspection checks the original attempt, named member receipt
and committed observation in a fresh preserved registry read. It requires
the supported ordinary create proof and a matching committed ready-source
fact and named reference.
It reports an attributed server error with eligibility withheld, or an
ineligible invalid request or provider success. Missing, generic or mismatched
evidence stays unresolved, and a durable member or source dispute withholds the
category. An attributed server error still lacks a verified Messages Batch rule
permitting resubmission of the exact unchanged request for that outcome.
OpenAI Batch separately requires verified original account continuity and new
upload authority.
[Issue #134 failure-evidence discussion](https://github.com/shmercer/judgmentLLM/issues/134#issuecomment-7658302028)

### Ordinary Anthropic Messages original waves

Ordinary native rubric and independent forced-choice comparative preparations
use the study envelope at every run size. Jobs split in seal order at 5,000
physical requests or 32 MiB of encoded POST bytes by default. Set
`--max-job-requests` and `--max-job-input-bytes` to use another target. The
installed study envelope supports up to 25,000 requests and 128 MiB per job.
The exact bytes include the UTF-8 JSON wrapper, commas, escaped prompt and
native schema. Grouped rubric tasks that share one request count once. One
item must fit its job byte limit.

The V14 seal records the effective limits and version 2 of the partition
envelope. Small preparations use the same lifecycle as multi-job runs.
Historical pilot and wave seals retain their original fields, limits, proof
identities and audit cuts, including the 512-request and 4 MiB and the
640-request and 32 MiB envelopes. Status uses the original ordinal as its
cursor. Study status returns at most 128 original jobs per page and reports
the full original and accepted job counts on each page.

Study submission reconstructs and screens each sealed row, verifies the
complete POST size and digest, and sends the exact bytes through the guarded
SDK from an owned temporary stream. SDK and transport retries are disabled.
Managed study submission defaults to a 30-minute local operation budget.
Managed scheduled collection uses the same per-pass default within the
requested overall wait. The backend derives the omitted I/O and result-row
limits from the seal. Explicit limits still apply.
An explicitly selected study retry with an overall wait uses that wait
for local selection verification and dispatch when the per-pass deadline
is omitted. The same registered selection can continue in the original store.
Minimal capture keeps the original input and result bodies hash-only in the
run store. Full capture retains permitted artifacts for later inspection.

The documented Standard Start tier allows 200,000 queued physical requests
across models and 1,000 Batch API calls per minute. Evaluation organizations
and workspaces can have lower limits, and other activity can occupy the same
queue. New managed cache-off study runs with no explicit
`execution.concurrency` rely on provider acceptance and the bounded local
invocation to admit original jobs. Set `execution.concurrency` before
preparation to select an outstanding-job limit for the run. Earlier seals keep
their recorded scheduling rules. An unverified create preserves its
reservation and pauses new submits.
The scheduler uses the original configured credential and store without
requiring account quota information. The provider's 24-hour processing window and
29-day result availability period are independent of the invocation deadline.
[Messages Batch limits](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
[Shared rate and queue limits](https://platform.claude.com/docs/en/api/rate-limits#message-batches-api)

`batch submit` starts eligible jobs within the invocation budget for a new
provider-capacity run. For the managed Messages controller,
`batch collect --wait --advance-waves` starts eligible queued jobs within
the existing overall wait and poll period. Collection without
`--advance-waves` reads accepted jobs. Historical compatible wave seals
also support advancing one eligible job with `batch resume`.
A named per-shard create proof can be
read offline, including after a receipt is retained and before its job is
projected. An intent with uncertain acceptance keeps its slot across
reopens. The original create is issued at most once.

Once the initial slots fill, each additional original job reuses a slot
released by any previously accepted job. The managed controller verifies that
release and binds it to the new job's create claim. Each release can be used
once. Once a slot is verified, the next create can proceed before the
controller reads another accepted job's result source. Original jobs still
submit in sealed order.
Historical serial waves retain their cumulative release checks.

The partial collection code
`original_wave_release_unverified` means the run lacks the evidence needed
to release an original job. Inspect the per-job proofs and collection status.
`collection_budget_unfit` means the current collection options cannot admit
the result source. Use collection options that can admit the sealed source.

Release requires the original create, terminal status, collector-owned EOF with
matching final metadata, and exact member receipts through that frontier. Each member's
committed observation, retained response and normalized result links must
agree with the original partition. Missing, withheld, duplicated or disputed
evidence holds the slot. A complete set of attributable provider failures
can settle. The published V3 provenance cut preserves all
prepared jobs and the accepted subset at its watermark. Grouped rubric tasks
share the physical observation and count usage once.

Study seals allow 64 KiB per framed result record including the delimiter.
The source allowance scales with the sealed job count limit. Collection
streams framed data and commits exact checkpoints. Anthropic serves the
source as a stream from the beginning. A fresh pass verifies the committed
prefix and continues into the tail. Set a wait budget that can accommodate
the prefix replay and remaining work. Shorter passes preserve committed
results and local budget exhaustion stays a partial collection outcome.
Full capture requires disk space for screened responses, normalized results
and provenance. Proof-pinned single-create settled publication retains its
historical single-job scope. Use named wave cuts with the study envelope.
[CLI workflow](cli-spec.md#run-and-collect-original-anthropic-messages-waves)

### Explicit retry of ordinary Messages Batch expirations

Ordinary configured native Messages Batch supports explicit retry on a
saved rubric or comparative run. Study retries partition eligible requests in
sealed order at the saved count and byte limits. Historical expiry-only
retry limits and authorization records retain their original interpretation.

A screened `expired` result is eligible when its original observation and
ended source are verified. A study seal can also retry an exact `api_error`
bound to an original errored observation by the screened member evidence.
Anthropic documents that an errored result did not create a message and that
a server error can be retried. An invalid request requires a changed request.
Canceled work, successful requests, unclassified errors, ambiguous or
disputed rows, and missing evidence are excluded.
[Anthropic result types and retry behavior](https://platform.claude.com/docs/en/build-with-claude/batch-processing)

The named original cut must include the pinned source and verified EOF for
each accepted job. The original members must reconcile exactly with the
provider's terminal counts. Before sending, job and member receipts are
verified again against the original account and run ownership.

The explicit command binds the retry ID and selection. Study registration stages members in bounded pages and can resume with the same selection. Activation seals every follow-up job and appends one physical attempt per selected request before dispatch. Provider parameters, logical
membership and comparative presentations are preserved. The only wire
request change is a new deterministic `custom_id`. The original
credential binding covers the new sender, and the accepted receipt is
committed before projection. Messages Batch sends the request body in
the create POST itself. Collection can project a saved acknowledgment
after restart. A pending or missing acknowledgment cannot authorize
a repeat create. A different retry ID cannot take that slot. Repeat the
same explicit retry command to advance by one job after its predecessor
has a verified terminal result stream and EOF. Ordinary collection can
recover and collect the accepted jobs. Only the explicit retry command
can dispatch another retry job.

On a study seal, `--wait-seconds` can register and advance the entire selection. On a historical seal with an already registered multi-job selection, repeat the exact
`batch retry` command with `--wait-seconds`. This also works for a one-job
retry with explicit request UIDs when the original wave seal's per-job
input limit exceeds 4 MiB. Each bounded pass reopens the selection with
the original account and releases run ownership between passes. Before sending, the executor checks the original named audit and
reverifies terminal counts, committed member evidence and collector-owned
EOF for every predecessor. It checks the remaining deadline at the create
forward boundary. A retained acceptance can be projected after
interruption. If acceptance cannot be established, the wait leaves the
operation unresolved and retains its capacity slot. Acceptance of all
jobs can still return partial while results are pending. Successful wait
completion requires verified terminal collection of the entire selection.

After collection, a new V3 audit retains both attempts, and a named
original audit retains its earlier results and usage. The comparative
crosswalk links both attempts to the original occurrence and order.
Aggregate usage once per physical observation. Unavailable token counts
and reported or estimated costs remain null in the audit. Original-only
settled rubric cuts should be saved before retry registration.
[Installed command](cli-spec.md#retry-eligible-anthropic-messages-batch-expirations)

## OpenAI generative Batch (M5 PR3)

Use the existing public batch services and CLI with V3 `openai/responses` or
`openai/chat.completions`, `execution.mode=batch_native`, cache OFF by default,
no requested tier and no bulk-live limits. Mock options are rejected even when
explicitly set to their defaults. Local status, stop and immutable export
require neither the SDK nor credentials. Preparation and wire reconstruction require **actual
installed metadata and loaded OpenAI SDK version 3.42.1**, checked before any
credential resolver or client. `uv.lock` remains unchanged.

Responses and Chat Completions are independently scoped. The Responses rubric
compiler accepts `prompt.structured_output: native` with
`prompt.native_mechanism: openai.responses.text.format` for exact `gpt-6-luna`
and `gpt-6.1-terra`. Each model has its own sealed Batch context. This selection
records a qualification probe with unknown serving support. Strict `auto` fails,
and non-strict `auto` still selects locally validated text. The Responses
compiler rejects unsupported native scopes or projections before submission.
See the [OpenAI study slice](openai.md#responses-native-schema-study-slice) for
the wire and fixture coverage.

Explicit-cache preparation uses the same native projection for both exact
Responses rubric models and seals policy revision 3 in manifest 13. Local Batch
preparation and inspection are available. Remote controls reject these seals
before SDK client setup.
[Explicit-cache preparation](prompt-caching.md#openai-responses-native-batch-preparation)

Manifest **13**, `openai-native-batch-v1` context/shard records and prepared request
**10** are additive. They use the shared output commitment **4**, protected renderer
and exact generative body builder, without a fabricated live submission identity.
The SQLite schema stays **4**; no migration or changed schema checksum is needed.
Mock manifest 12, old stores, normalized JSONL/CSV/R schema 1 and CLI envelope 1
keep their original encodings. OpenAI audit manifests/reports use **2** and typed
OpenAI job/source/selection/admission records; mock audit version 1 stays strict.

### Exact requests and usage

Each JSONL row binds the immutable member digest through `custom_id`, `POST`, the
exact `/v1/responses` or `/v1/chat/completions` URL and exact shared body bytes.
Grouping, numeric representation, requested controls and omission survive restart.
Responses maps a requested cap to `max_output_tokens`; Chat maps it to
`max_completion_tokens` and sends `n=1`. Both send `stream=false`, `store=false`
and the existing default service representation. With cache OFF, both endpoints
use the existing cache representation without breakpoints. Responses sends
`truncation=disabled`. An omitted output cap stays
omitted; there is no default, clamp, provider fallback or body-field deletion.
`store=false` is deliberately different from omission and does not remove Batch
input/output Files. Any serving rejection of the exact body fails rather than
silently changing it.

Usage is mapped from each attributable member's documented route-specific usage.
The immutable physical member receipt accounts for it once, including grouped
traits and repeated/reordered rows. Cached/reasoning counters retain their parent
relationships; totals, unknown usage and costs are never inferred. Polls, file
reads and aggregate job counts do not add scientific usage. Reported model,
response ID, SDK and `native_batch` provenance remain attached to that member.

### Mutation uncertainty and privacy

The official asynchronous Files/Batches SDK uses fixed HTTPS routing, explicit
credentials only, no SDK retries, environment proxies or redirects. A final wire
check covers exact multipart fields/file bytes, create metadata/body and the
original cancel target. Upload intent precedes forwarding; screened acceptance
receipts precede SQL projection. An acknowledged upload is reused.

The Batch HTTP client ignores response cookies, and the final wire check
rejects outbound `Cookie` headers.

Lost upload acknowledgment requires a unique bounded Files-list match by opaque
operation filename **and exact reconstructed authorized input bytes**. Lost create
acknowledgment requires both the unique list match and direct job retrieval to
match the original operation metadata, input file and route. Incomplete or
conflicting evidence, multiple matches, absence, 404/503, timeouts
and failed lookups remain unresolved. OpenAI supplies no old-sender fence in this
implementation: it never receives an automatic successor or ambiguous resend.
A finalizing accepted job remains accepted through a transient poll failure and
resumes the same IDs. A historical stop or cancel-all record remains
verifiable in its original store. Collection remains available, and ordinary
recovery never sends a cancel to a newly discovered job from that historical record.

Only screened typed projections cross hashes, immutable artifacts, SQLite/WAL or
exports. Arbitrary control bodies and their hashes are discarded. Full capture
retains approved originals or a labeled safe derivative; minimal capture keeps
approved hashes/typed evidence only. Authentication fields, unsafe identifiers,
unknown member keys and unauthorized text never gain an original hash. No partial
raw/encrypted spool is used to bypass screening. Upload and result Files request
30-day expiry; output expiry is explicit at create. This is not a zero-retention
claim, and `store=false` does not eliminate provider-side Files retention.

#### OpenAI Batch diagnostics

Audit v2's `controls.jsonl` and `controls.csv` include
`openai_batch_diagnostic_v1` records under the `openai-diagnostic:` cursor
namespace. Each call records its phase, operation, and local call ID. Its
neutral header fact preserves a screened HTTP status and request ID even when
the body, SDK wrapper, or local JSON decoder later fails. A second fact can
describe the failure or lookup outcome. SDK validation failure requires the SDK
exception to identify the same successful HTTP response. Unattributed failures
remain indeterminate. Result rows use their own status and
request ID, tied to a sealed member and source position. Initial metadata
binds to the ready slot. File content and the post-EOF metadata check bind to
the pinned source. Optional metadata is explicitly null when unavailable.

One syntactically valid, credential-free `req_` request ID is eligible per
call or row. A code is eligible only when all reported non-null candidates
agree on one of `batch_cancelled`, `batch_expired`, and `invalid_json_line`.
The only sources are buffered HTTP error `error.code`, bound failed or expired
job `errors.data[*].code` (up to 32 entries), and attributed member
`error.code` or `response.body.error.code`. Unread error bodies are closed
without draining. Buffered bodies must pass the existing byte debit, control
ceiling and identity-encoding check before code extraction. The diagnostic record
contains no error text, arbitrary headers, or assessment text.

On HTTP 200 OpenAI Responses Batch rows, `response.request_id` may be omitted,
null, a screened `req_` ID, or a canonical lowercase hyphenated UUID v4 with
the RFC variant. The UUID is eligible for exact evidence after the usual wire
and decoded secret scans. The screened derivative omits it, and the row
diagnostic reports `member_request_id` as null.

The sole original control-body retention exception is a screened direct
upload/create `2xx` acknowledgment in full capture. The upload body must match
the sealed filename, purpose, byte size and screened file ID. The create body
must match the sealed input file, endpoint and exact three operation bindings,
with a screened job ID and documented status. Only closed typed fields are
eligible, including documented timestamps, screened file IDs, and the
three integer request counts. Free text, unknown fields, non-null job errors
or usage, and credentials in the original or decoded body disqualify this
private copy. Eligible exact bytes are linked privately to the original intent
and committed acknowledgment. Neither the bytes, digest, nor private reference
appears in audit exports or is captured in minimal mode.

Diagnostics are append-only and independent of acceptance and source progress.
A successful empty lookup can report `no_match`. Empty and inconclusive lookups
leave the original intent unresolved. An observed HTTP rejection authorizes no
retry. A restarted collection leaves
earlier prefixes as recorded and reuses an already published row diagnostic
if interruption preceded its cursor advance. A diagnostic write failure
preserves response cleanup and any valid acknowledgment before surfacing
a local persistence failure. For an already buffered mutation response, the
header diagnostic waits for byte charging and local receipt settlement. Later
diagnostic work on a valid receipt also follows settlement. The existing
deadline still blocks new forwards and body reads.

New result receipts screen the original wire bytes and decoded envelope strings
before retaining an exact body or its digest. This includes metadata omitted by
the derivative. Decoded assessment strings are screened directly before
retention or normalization. A safe derivative may still be kept under the
existing capture rules. A source-bound screening cut preserves committed prefix
positions and a bound historical receipt whose cursor has yet to advance. An
identical repeat may reuse its bound receipt. New evidence uses the current
screen.

Newly withheld Responses rows commit a versioned, source-position digest in the
cursor. A pre-upgrade withheld step is eligible on replay only when it matches
the exact legacy cursor at that position. Both that historical cursor and the
active cursor require retained, verified artifacts. Validated rows use their
retained-byte digests, and the complete committed prefix must match before
collection can admit unread rows.

Use the repaired version for Responses Batch collection and recovery. Even with
identical file bytes, older collectors compute a different prefix for an
unfinished Responses source if the committed prefix contains a new withheld
digest or an accepted row with a UUID request ID. They record a sticky
`source_conflict`, which excludes that source from collection across restarts
and after upgrading.

In full capture, an interruption can leave an exact UUID receipt on disk before
the normalized result is committed. Older recovery rejects the UUID when it
re-screens the retained row and records `unsafe_evidence`. The receipt stays in
place and normalization remains pending. If the row is still ahead of the
cursor, older collection can advance past it as withheld.

Local status, audit inspection, and export can read the existing `BatchCursorV1`
schema in either version without replaying provider rows. Exhaustion closes the
source to backfill.

#### Original Responses Batch failure categories

The private offline member reader takes a saved V2 audit bundle ID and the
original attempt and member keys. It can return `batch_expired` or
`invalid_json_line` from the top-level Batch error of an original Responses
member. A hash-only artifact binds the allowlisted code to the exact member
receipt in the owned transaction that commits the observation. The screened
row, receipt, cursor, audit companions, and generic outcome and usage keep
their existing formats. Neither capture mode retains an original error body
or its digest.

Pending members, historical receipts without the commitment, and unknown
errors yield no category. A different or absent code on attributed replay
withholds the original category, including from old audit cuts. The reader
also checks for a conflicting member, source, or committed cursor step and
verifies the named audit and original receipt without credentials or provider
access. A position-based row diagnostic can predate the committed observation.
The returned code
carries only the observed classification. Replay eligibility requires separate
provider and account evidence.

#### Offline selection of original Responses Batch retry candidates

Backend callers can call
`judgmentllm.execution.openai_batch_retry.select_openai_batch_retry_candidates`
with the original store, run ID, saved V2 bundle ID and a private scratch
directory outside the store. Omit `request_uids` to inspect every original
physical request in the bundle. Supply a nonempty sequence of distinct
`request_uid` values from `members.jsonl` to inspect a subset. Unknown request
IDs fail the selection. Each request appears once in original order and
retains its original attempt, member, shard, submission and logical task IDs.
The report carries both the saved audit manifest digest and original source
manifest digest. Its `requests` include a reason per physical request, and
`candidates` selects the rows with `verified_expiration`.

The selector verifies the named audit once and checks current disputes and
later attempts in the same read-only registry snapshot. OpenAI documents that
requests which did not execute within the window appear in the expired Batch's
error file under their original `custom_id`. A candidate needs that independently
bound `batch_expired` evidence, the original upload and accepted create
receipts, the expired job's authorized error file, settled output and error
roles, and an errored result for every task of the original attempt in the
saved cut. An explicitly absent output role counts as settled. For present
files, the saved cut must include both EOF and the matching
`source_exhausted` admission record. Both must agree with current evidence.
The original member receipts must account for the exact file prefix.
Use a newer named cut if collection or normalization completed after the saved
cut. [OpenAI Batch expiration](https://developers.openai.com/api/docs/guides/batch#batch-expiration)

A successful task excludes its entire physical request. A later attempt,
durable stop, or cancel-all command also excludes the original request, even
when the command reference is still awaiting registry projection. Pending or
uncertain acceptance, absent observations, historical failures without a bound
category, and disputed evidence remain unresolved. `invalid_json_line` has no
unchanged-request retry basis. Chat Completions and other providers are outside
this selector's scope.

The selector also backs the credential-free `batch retry --inspect` command.
Inspection reports what the saved and current evidence establish. For ordinary
waves, the named cut must also contain collector-owned EOF for each present
file of an eligible job.

#### Explicit eligible-failure retry for ordinary Responses Batch

`batch retry` opens one existing ordinary direct rubric or comparative
Responses V13 run, verifies the original accepted jobs and the named V2 audit,
and uses the same configured `OPENAI_API_KEY` through the transport. A
different or unavailable original credential produces
`retry_account_unverified`. Key rotation cannot prove continuity for this
route. Staged, study-approved, explicit-cache, Chat Completions, legacy
unbound preparations are outside this scope.

Each distinct retry ID freezes the requested selection in original order. With
no selection the command takes every currently eligible original physical
request at that cut. An explicit selection must consist entirely of eligible
original request UIDs, including every task of each grouped request. The run
owner verifies the saved evidence again immediately before each POST,
including current disputes and stop or cancel-all references. One owned
transaction registers the retry identity, every attempt and parent receipt
link, and the retry input shards. Each selected physical request stays whole.
The exact sealed provider request bodies are reused with new Batch member
keys. Each original request can acquire at most one retry attempt through
this route.

For an ordinary wave run, all original jobs must be accepted and settled
before a retry can send. An oversized selection is packed in original order
into consecutive jobs under the sealed request, encoded-byte and estimated
queue limits and the existing per-retry job ceilings. The executor checks
the registered original row lengths before rebuilding bodies, then verifies
the rebuilt job sizes before authorization. A request that cannot fit by
itself prevents authorization of the selection.

One retry ID owns the full partition and its durable attempts. Each explicit
retry invocation can send one job. The next job is eligible for dispatch
after the prior job has a verified create receipt, terminal status, settled
results and collector-owned EOF for all of its result files. A verified
member error can settle a job and release the slot. An interrupted or
uncertain job holds the slot, including against a different retry ID.
Plain collection reads accepted retry jobs using their own receipts alongside
the original jobs. The `original_jobs` field continues to report the sealed
original jobs, and the combined audit includes each registered retry job
visible at its cut.

An interruption leaves the original retry identity recoverable. Reissue the
same selection, audit bundle and retry ID. The executor projects an exact
retained receipt or reconciles the same journaled operation using OpenAI's
screened upload and create lookups. A matching upload requires the authorized
file bytes. A matching create requires the exact job metadata, input and
retrieval. An inconclusive lookup leaves the operation unresolved. The
executor will never repeat an existing POST intent. Retained evidence of an
attempted upload or create blocks another send even when its journal row is
missing. The retry keeps its slot in an ordinary wave run. A later create
can proceed after accepted upload recovery if the selection is still eligible
and the run remains open to sending. A different retry ID cannot claim an
already registered request.

Use ordinary `batch collect` or `batch resume` once the retry create is
accepted. These controls use the original credential and the receipts for
each accepted job. They can project a saved create acknowledgment locally.
Repeat the explicit retry command to advance to the next job after collection.
For a registered multi-job selection, `batch retry --wait-seconds SECONDS`
can do both within one overall deadline. Each bounded pass reopens the saved
selection under run ownership and uses the original credential. Before a new
upload or create, it verifies the original jobs and the cumulative release
of the preceding retry jobs, including each accepted job's terminal
evidence, exact member results and collector-owned EOF. A cancelled or
provider-failed job cannot release the next slot in this mode. A verified
expiration can release it. An inconclusive lookup ends the wait with
partial status and leaves the journaled operation for later reconciliation.
Contradictory receipt projections hold the slot even if the latest projection
matches the retained receipt. At the end of each pass, status reports the latest
verified, projected create receipt and counts from the same owned journal read.
This includes acceptance projected as a wait expires. An intent or retained
receipt without a committed acceptance projection remains pending for recovery.
The waiter releases run ownership between passes.

V3 retry passes size local recovery from the saved member count before
reopening the retry journal. When recovery uses this automatic allowance, the
regular collection window starts after recovery. Release verification and
staging the next upload also have workload-based allowances. The overall wait
caps every stage. An explicit pass deadline covers recovery and the rest of
the pass. If collection finishes after the regular pass deadline, a fresh
pass verifies release.
Before each retry upload and create, the executor rechecks the retained
expiration evidence for all members of that retry job, including those from
earlier original waves. The Python API validates explicit I/O and result-row
limits against the saved V3 input and result envelopes.

The original create proof and named audit cuts stay available. Publish an
original-only settled cut or export its original rubric schedule before
starting an operational retry. Use a new ordinary provenance bundle for the combined attempts.

Scientific results retain both attempts. One physical observation accounts
for each returned Batch member regardless of logical task count, repeated
collection, or retry. Usage and cost follow the provider evidence for each
attempt, with unavailable values left null. See the
[installed command](cli-spec.md#retry-eligible-openai-responses-batch-failures)
and [R contract](r-interoperability.md#retry-eligible-openai-responses-batch-requests).

### Pinned source bytes and real EOF

A stable source slot binds manifest, shard, original accepted create/submission
and output/error role; returned file IDs or sizes never redefine it. The immutable
binding pins the screened terminal job, accepted input/upload, exact endpoint,
create receipt, role/file ID and **actual Files metadata `id`, `purpose` and strict
nonnegative `bytes`**, including zero. Metadata is read before every content GET
and rechecked after real EOF before exhaustion. Changed association, file ID,
purpose or byte size is a conflict; the earlier pin, results, cursors and exports
remain evidence. Equal bytes from another job or source cannot repair a mismatch.

The local source admission limit is **8 MiB per present file**, independently for
output and error. This is a local safety limit, not the provider's maximum file
size. A legal larger provider file fails collection with `source_limit`, before
content retrieval, and never triggers another submission. Existing input limits
remain 1,000 members/16 MiB per shard and 1 MiB per result record.
Ordinary original waves use their own sealed input and source envelope.

Actual content bytes are counted from zero on every complete download, including
replayed prefixes, UTF-8, CRLF, whitespace and lookahead. Before parsing or hashing
any row from a chunk, the entire chunk must fit the pinned byte count. Overrun is
rejected immediately. Exhaustion requires actual iterator EOF **at exactly the
pinned size**, complete framing/admitted rows, a verified saved prefix and the
unchanged final metadata. Matching length, an empty chunk, quota, terminal job or
complete member outcomes does not establish EOF. A present zero-byte file still
requires its content GET and real EOF; an absent slot is a different typed fact.

### Bounded replay and fair ready-source selection

One invocation admits at most one **present** file unit. Defaults stay 30 seconds,
1,024 I/O steps, one poll round and 128 result rows, with chunks at most 64 KiB.
For pinned size B, admission reserves `64 + 4*ceil(B/65536) + 2` steps (at most 578)
for replay, unread tail and EOF/control verification. The received-byte ceiling is
`max_io_steps * 65536`, shared by all control and content reads in that invocation.
Every physical read is charged before SDK buffering, JSON parsing or row handling,
including accumulated metadata, cached transport bodies and replayed prefixes.
The existing per-control 1 MiB and exact pinned content-size ceilings also apply.
Only a 2xx content response uses the pinned file size. Non-2xx responses are
rejected before the SDK can read or parse their error bodies: unread streams are
closed without draining, and already cached/eagerly read bytes are charged to
the control ceiling and shared byte budget. A failed debit or close stops the
invocation without claiming reconciliation. HTTP error text never advances a
cursor, supplies usage, establishes EOF or replaces the accepted job/file evidence.
After the initial metadata has been charged, content admission requires exactly
`2*B + C` remaining bytes, with `C = 1048576` for the bounded final metadata read.
Insufficient caller bounds produce a transient `collection_budget_unfit` and
partial result before content GET, without a collection debit. A fresh invocation
can retry with default bounds. Actual transport advances, including fragmentation,
consume the budget. This reserve is a controlled-delivery
proof, not a minimum-throughput promise from a provider or transport.

A separate durable collection admission is registered only after selected-source
reconstruction, metadata screening and both reservations, immediately before
content retrieval. Expiry before this point leaves no collection debit and is
retryable in a fresh invocation. Only a verified frontier advance or real EOF
resets that source's no-progress
allowance. Metadata, polls, another source's progress, changed options and fresh
processes do not reset it. Three admitted attempts with no advance produce sticky
`collection_no_progress`; process death consumes its registered attempt. There
is no fourth read or silent permanent partial loop. Over/underrun, unsafe metadata,
association conflicts and framing failures terminate that source immediately.
Proven prior outcomes/usage remain intact; independent eligible sources can still
be collected. Current collection failures are surfaced as processing errors
(exit 1) and local status exposes their durable summary; ordinary pending work
continues to use partial/exit 3.

A screened terminal status and both ready slots project atomically. Collect/resume
replays local stop facts and examines a durable finite ready cut **before unrelated
remote reconciliation, submission, cancellation or polling**. Keyset pages hold at
most 128 ready references. The selection and projection cursors include monotonically increasing sequences so append-only fact deduplication cannot suppress a repeated rotation. The selection cursor records the last considered slot,
rotating before reconstruction or I/O, so an earlier stalled collector cannot
starve a later known eligible source across persistent or fresh processes.
Durably exhausted/failed slots are excluded through the existing fact index.
Prelude budget expiry is explicit retryable `selection_pending`; it creates no
sticky failure or collection debit. Earlier budget-only control facts remain
audit evidence and do not exclude eligible sources. Pending selection cannot fall
through to
an unrelated stalled poll. Only the selected shard is wire-reconstructed; required
global local integrity checks remain mandatory and bounded admission failures are
visible. Local receipt projection is separately paged after known ready selection.
Unknown/undiscovered provider files are not promised progress. Explicit poll stays
poll-only; a collector-only resume does not consume a deferred explicit retry.
Continuation SDK readiness failures use the public safe diagnostic boundary before
adapter/client construction, credentials or HTTP; untrusted version/error text is
not included in diagnostics.

### Ordinary OpenAI Responses original waves

The V3 envelope applies to ordinary native-structured Responses with the
existing full-capture, cache-off, explicit output-cap and omitted-sampling
conditions. It covers grouped rubric requests and supported comparisons.
Generation controls continue to use the existing route contract.

Preparation packs sealed physical requests in order against the smallest
applicable limit. The default is 5,000 requests or 32 MiB (33,554,432 bytes).
Use job options for up to 25,000 requests or 128 MiB (134,217,728 bytes).
OpenAI publishes 50,000 requests and 200 MB (200,000,000 bytes) per batch,
and 2,000 new batches per hour. Input accounting includes the exact UTF-8
JSONL bytes, newline, escaping, prompt and native schema.

The queue estimate rounds twice the complete row size plus 4,096 up to a
multiple of 1,024, with a floor of 8,192 input tokens per request. An
explicit allowance can split the job sooner. Supply a known model allowance
with `batch_capacity` or use the existing `queue_input_tokens` and
`queue_utilization_percent` controls to set an estimated share of the
total model pool. New managed runs without an allowance use provider
acceptance within their invocation bounds. The estimate does not measure
provider tokenization or all account activity. Other Batch jobs and
applicable Background requests can share the pool.
[OpenAI Batch rate limits](https://developers.openai.com/api/docs/guides/batch#rate-limits)

Historical serial seals can retain a Build tier assumption of 20 million model input tokens for
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) and
3 million for [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra).
At 80 percent utilization this fits at most 1,953 and 292 physical requests
respectively, with fewer for larger requests. Those seals still require
their predecessor release evidence.

New seals page original job metadata and report the boundary that started a
new job. Upload verifies the retained physical row commitments and the exact
SDK multipart controls and bytes. The staged verified input is private and
file-backed. Each accepted job retains its original upload and create receipt.
Status counts missing attempts with a single registry set difference. Audit
and retry verification read each attempt's result links through the existing
task membership index. Historical stores need no schema migration.

The V3 collector applies the same bounds to original and retry jobs. A present
output or error file may have up to the actual job's physical request count in
frames, with a 256 KiB limit per complete frame including its delimiter, and a
per-file limit equal to that count times 256 KiB. Duplicate and withheld frames
also count. Limits are applied to actual encoded source data. The generation
output-token cap does not establish the encoded record size. Oversize,
malformed, extra or contradictory evidence leaves the source unsettled and
retains committed results.

An extended wait can keep a progressing File read open until a finite
source-specific deadline, capped by the overall operation deadline. The default
source allowance is 30 seconds plus the larger of 90 seconds or the pinned
bytes divided by 128 KiB/sec plus physical members divided by 16/sec. This is an
execution budget, with a 30-second maximum idle interval between nonempty
fragments. Explicit per-pass deadlines, I/O steps and row caps remain binding.
A new process uses a full File GET and verifies the previously committed prefix
before accepting its tail. Matching, previously screened exact rows need no
repeat normalization. Withheld and redacted rows still use the existing screening
and prefix proof. Every present role needs exact EOF and final File metadata.
A repeated transport failure before the saved frontier may return partial.
[Files content API](https://developers.openai.com/api/reference/resources/files/methods/content)

Historical V1/V2 envelopes retain their job count, original and retry input
limits, record/source limits and replay timing. V2 originally capped originals at
512 requests and 32 MiB, with 128 MiB per source. Its ordinary retries remain
bounded at 48 requests, 2 MiB of input and 12 MiB per source or the smaller
saved limits.

Opt-in wave wait uses the original account, a durable intent and one accepted
create receipt per original job. It advances after terminal status, verified
EOF of every present source and exact result evidence for every member.
An omitted/disputed role, an incomplete result set or an uncertain send holds
the slot. A complete error-only result set can settle. A new wait invocation
can continue local collection and original unsent work after a timeout or
interrupt. In this mode, an unfit collection budget returns partial with
`collection_budget_unfit` and keeps the original checkpoint for a fresh
invocation. A ready-source pass can run again immediately when a collection
cursor advances or a source reaches verified EOF. The SDK's automatic retries
are disabled. V3 may size a fresh advancement pass for local verification of
the predecessor and next upload. This remains inside the overall operation
deadline and an explicit pass deadline takes precedence. Provider refusals of a
forwarded create remain held until authoritative recovery is available.
The provider's per-job 24-hour window and the local invocation deadline are
independent. [CLI workflow](cli-spec.md#run-and-collect-original-openai-responses-waves)

### Acceptance and later gates

The installed V3 capacity campaign exercises the count and encoded-input
limits independently, an expanded retry, and an interrupted explanatory
result file above the historical 128 MiB source limit. A separate installed
case collects verified expirations from two original jobs and explicitly
selects 25,001 requests through the CLI. It resumes an interrupted
registration and verifies all retry attempts are prepared before any retry
POST. Run those fixtures as a separate isolated resource campaign with the
tested wheel installed. The routine status regression pages through 257
prepared jobs and compares the same aggregate totals on every page.
Set `JUDGMENTLLM_TEST_WHEEL_PYTHON` to the wheel environment's Python and
`JUDGMENTLLM_TEST_OPENAI_RESOURCE=1` to enable the large fixtures and record
per-command wall time, peak RSS and sampled temporary bytes. Use the existing
[local verification isolation](local-ci.md) and block external network during
the test run. Routine CI retains the reduced workload, historical and resource
regressions.

```console
python -m pytest -n 0 -m resource tests/test_openai_study_capacity_cli.py tests/test_openai_expanded_collection_cli.py tests/test_openai_original_waves_cli.py
```

Synthetic offline regressions cover both routes and capture modes: exact live/body
parity and omission, actual SDK guards before secrets, ambiguous acceptance,
accepted-finalizing poll failure/same-ID resume, reordered/error-only/partial data,
immutable IDs/exports and once-only usage. Fresh real processes use a persistent
independent fake service. Pressure includes 192 roughly 32-KiB valid result rows,
real prefix replay beyond the 128-row quota, an independent error source and a
multi-shard early stalled poll with a later already-ready source. Size tests cover
zero, exactly 8 MiB from bounded records, +1, false metadata, over/underrun and job/
file/role changes. Both capture modes scan retained artifacts, WAL/staging and
prohibited hashes. A slow or over-fragmented transport must surface bounded failure,
not be mislabeled as a successful controlled fixture.

Run Standard verification, strict R including the
[installed gate](r-interoperability.md#subphase-5-installed-cli-lifecycle-acceptance),
and relevant native process and resource tests. Preserve memory and cleanup
bounds. Use a key-safe runner with private scratch and disabled external
networking for offline work. **Live authorization is
another later gate**: exact reviewed source/plan, account, routes/models/cases,
per-row output caps and cumulative jobs/tokens/spend/time/retention/cleanup must be
approved before any credentials or provider calls. Earlier study consent does not
transfer. No implementation, offline fixture, qualification command or SDK match
authorizes paid use, publication or merge.

### OpenAI Responses native comparative preparation

Issue #155 adds offline V3 preparation on the exact `gpt-6-luna` and
`gpt-6.1-terra` Responses Batch routes. Starting with the
[#39 comparative configs](../examples/study-native/sources/cj/README.md),
select `execution.mode: batch_native`, `prompt.structured_output: native`
and `prompt.native_mechanism: openai.responses.text.format`. Keep independent
grouping, cache OFF, ties and explanations disabled, and omit temperature,
top-p and tier. Omit reasoning and use the archived 2,048 output cap to
reproduce the study wire. Offline preparation also accepts the exact typed
[OpenAI reasoning controls](reasoning-controls.md#openai-responses-native-batch-preparation-114-132).
`batch prepare` seals the keyed JSONL, and
`batch crosswalk` exposes the original and presented orders and committed
attempts before collection. Each scheduled comparison, reversal and
intentional repeat has its own request.

The strict projection requires one `winner_id` from `essay_01` and
`essay_02`. The existing position mapping resolves the winner in the
occurrence's presented order. The #39 Responses schema supplies no
probability or confidence observations, so these normalized fields remain null.
An extra field invalidates the assessment under the closed contract. Safe
original evidence remains available in full capture.

For this comparative scope, an explicit plain-text format, `strict: false`,
or a completed response with non-null `incomplete_details` makes the assessment
invalid. The output receipt keeps attributable usage once, and the normalized
winner and derived R score stay missing. Omitted or null metadata retains its
existing interpretation.

Manifest 13 records `native_comparative: true` for this scope. The field
is absent for historical, text and rubric runs.

#### Ordinary comparative submission and recovery

An explicit `batch submit` or `submit_batch()` on one prepared comparative
shard uses the configured `OPENAI_API_KEY` as the execution credential. The
same command works noninteractively. It reconstructs and verifies the exact
sealed upload before credential lookup, journals the sender and operation
intents, and may upload one file and create one Batch job. An omitted output
token cap stays omitted. Optional member, upload-byte and per-member output
cap limits constrain the prepared workload. They provide no estimate or
guarantee of charges. The fixed OpenAI origin, native Responses schema,
cache-OFF policy and requested 30-day Files expiry apply.

The initial submit checks that the I/O step limit fits the upload chunks,
create request and minimum acknowledgment reads before recording the sender.
A rejected limit can be increased for the first send. The actual acknowledgment
streams can consume more steps. A send with uncertain acceptance still needs
the original verified receipt for recovery.

A successful ordinary submit returns the verified `create_receipt` and seal.
Repeating submit returns the original receipt. This also works for a historical
sealed comparative run with a verified original receipt, including when local
status still shows zero accepted jobs after a crash. The runner verifies the
historical approval, sender and receipts and projects the job locally. Local
receipt recovery works after approval expiry and without credential lookup.
When a consumed sender lacks a verified create receipt, ordinary submit leaves
acceptance unresolved and returns partial completion without provider calls.

Plain status stays offline. Status refresh, collect and resume on an ordinarily
submitted job only read the verified original job and sources, using the same
bearer under the fixed credential-scoped routing. Short wait requires a job
already projected locally. Extended wait can project a verified create receipt
before fixing its read scope on the first pass. The store retains a private
keyed verifier for continuity across processes. A replacement key cannot prove
continuity from OpenAI's Batch responses. Historical sealed remote controls
retain the original sealed qualification path below. Scientific retry and
comparative remote cancellation remain disabled.
[Installed CLI and Python usage](cli-spec.md#ordinary-openai-responses-comparative-submit)

#### OpenAI Responses comparative admission

The [installed approval and submit commands](cli-spec.md#openai-responses-comparative-admission)
use the existing one-job owner approval in a private Linux store and require the
original Secret Service item selected by `provider=openai`. Approval binds the
exact seal, one shard, member and upload-byte caps, explicit per-member output
cap, expiry, the owner's two consent flags and explicit monetary ceiling, and
the independent budget packet's SHA-256. The seal also binds the exact model,
route, native schema, cache policy, capture and requested reasoning.
The omitted study baseline stays absent on the wire. Temperature and top-p
remain outside the scope. The runner reconstructs the sealed shard before
looking up credentials for approval or the first submit.

The version-1 budget packet binds the exact model and endpoint, private store,
manifest, shard and upload digest, physical member count, exact output cap,
approval expiry, and requested input and output Files retention. It commits to
independently reviewed evidence for a conservative billable input bound over
the entire shard, uncached upper-bound Batch rates for every billable outcome
and the provider retention terms that apply to the job. The cost calculation
reserves the full output cap for each member, including billable reasoning,
and compares the total to the owner's ceiling using integer arithmetic. The
owner's ceiling must fit inside the independently reviewed ceiling. Upload
bytes limit transport size. They provide no billing token count.

The transport requests a 24-hour completion window and 30-day input and output
Files expiry from creation. Each Responses request sets `store: false`.
The provider retention evidence must cover this policy and account terms,
including any applicable retention beyond the Files expiration request. The
owner verifies the project selected by the original credential and reviews
capture and cleanup outside the runner.

The private budget issuer boundary has an offline synthetic fixture. The
production issuer must independently authenticate and supply the immutable
packet and expected digest for the exact job, backed by reviewed OpenAI
Responses Batch token bounds, account-applicable rates and retention evidence.
There is currently no such trusted production source. Approval and new submit
through the sealed qualification path fail before credential access without it.
Operator files, config and documentation supply no authority at this boundary.
Receipt-backed reads use
the original approval and receipts without consulting the issuer.

One explicit submit consumes the sender and can forward one upload and one
create, both under expiry and durable intent checks. Replay, uncertainty and
receipt-backed reads never authorize a new mutation. Comparative remote
cancellation and scientific retry remain disabled.

#### Receipt-backed comparative collection

An admitted original comparative job can use the public
[keyring collection controls](cli-spec.md#openai-responses-comparative-collection).
They require the exact original V13 seal in its private Linux store, a current
keyring approval, the original sender, and matching upload and accepted-create
receipts. Older approvals still permit reads of their original receipted job
within their original bounds. The runner checks
those local bindings before accessing the original Secret Service item. A fresh
process can project an accepted create receipt that was saved before a crash.
Plain collect reads ready sources, collect with `--wait` can poll the accepted
job, and resume can refresh and collect it. The collector reads only from the
original job and its authorized result sources. Pending jobs and unread result
evidence return partial and remain recoverable under the same seal.

A missing or conflicting receipt stops collection locally.
The [installed synthetic fixture](../tests/test_openai_comparative_batch_cli.py)
exercises public approval, submit and receipt-backed recovery, and verifies
one upload and one create for the entire run. Exact provider serving
qualification, independent operational approval and any paid run remain open.

### Ordinary direct rubric submission and recovery

The ordinary Responses rubric route admits one original cache-OFF V13 shard
with strict native output on exact `gpt-6-luna` or `gpt-6.1-terra`. It accepts
grouped and independent scoring, the existing supported reasoning controls,
and the original explanation order and scored exemplars. Submit requires an
explicit output cap and omitted sampling. The caller can apply the existing
optional submit workload limits before the first send. The study collection
bounds apply to ordinary direct rubric controls.

The initial explicit submit verifies the prepared bytes and journals one
sender before upload and create. The original sender binds the same bearer
to the store instance, run, manifest and shard. Recovery verifies the
retained upload and create intents, receipts and job projection before any
provider read. Recovery projects the verified create receipt under executor
ownership and checks its named reference before credential selection and
forwarding. Job refresh checks the original manifest, shard and create
operation in the provider's metadata before admitting result sources.
Store-only refresh of a minimal Python-origin run checks for a direct
sender under executor ownership before dispatch. If a direct sender exists,
supply the original RunSpec for receipt-backed refresh.
An accepted receipt saved before projection can be recovered
locally by repeating submit, even with credentials absent. Lost acceptance
without a retained create receipt remains partial across processes. An
upload alone cannot authorize create after interruption. Scientific retry
uses the [explicit eligible-failure command](#explicit-eligible-failure-retry-for-ordinary-responses-batch).
Study approvals and
their original sealed controls continue to apply to approved study jobs.

Publish a V2 provenance audit for a selected state and reopen it by explicit
bundle ID. The verified cut retains its original members, job, operations
and results even after later collection. A grouped request contributes one
physical usage record across replay and scoring fan-out.
[CLI usage](cli-spec.md#ordinary-openai-responses-direct-rubric-submit)

Use [`batch rubric-schedule`](cli-spec.md#verify-an-original-rubric-batch-schedule)
to read the original planned score and explanation requests for that cut.
The reader checks the original create receipt at the selected cut, validates
the sealed essay index and trait grouping against the audit's physical
members, and includes tasks with no result rows. The schedule stays separate
from attempt and usage evidence in the existing audit.

### OpenAI Responses study approval

For [#134](https://github.com/shmercer/judgmentLLM/issues/134), native rubric
submission with sealed study controls on the two exact Responses models uses
the original [owner approval and manifest seal](cli-spec.md#openai-responses-study-admission).
The installed CLI reconstructs the frozen request before credential lookup and
checks the private Linux store, one original shard, expiry, request count, upload
bytes and explicit output-token limit per member. Direct rubric approval also
admits the sealed `generation.reasoning` effort and mode supported by the exact
Responses route. Reopening uses the same capability facts as preparation and
reconstructs the original shard before the first credential lookup. An omitted
control stays absent, and explicit `medium` or `standard` remains part of the
original request. Temperature and top-p are outside study approval. The exact
route, model, inputs,
capture and collection limits come from the seal. The existing collection caps
are 8 MiB per source, 1 MiB per record and 128 rows per invocation, with a
30-second invocation deadline, up to 30 wait polls and 1,024 I/O steps. These
are request and collection bounds. Spend, provider-side retention and cleanup
require separate operational approval and evidence.

The approval binds the exact selected `OPENAI_API_KEY` through a nonce and
keyed verifier in the private store. The SDK sends the verified bearer on the
fixed public origin with no project or organization header. The approval's
opaque commitment and the original sender token bind the existing upload/create
intents and their receipts. Only the first explicit, authorized submit can
allocate those operations. Later invocations can recover positive evidence for
the original operations using the approved bearer. Every remote request checks
approval expiry before forwarding, including reconciliation listings, job polls,
Files metadata and content. Local verification and publication of evidence from
an already-forwarded request can continue under the invocation's existing bounds.
Uncertainty leaves work unresolved. A missing acknowledgment, an upload-only
receipt or a consumed sender cannot authorize a fresh upload or create. The
checks rely on an intact registry and store controlled by its owner.

The public Files and Batch APIs provide access and operation identity. A
retrieved job can verify its ID, input file, endpoint and operation metadata.
These fields provide no authoritative identity for the credential's current
billing account or project. The local verifier proves equality to the selected
bearer. An `account_scope` label, a successful GET and matching metadata do not
prove account equivalence for an earlier or replacement credential. OpenAI
documents an organization response header for the current request. That header
carries no project identity and the Batch adapter retains no original account
binding from it. Project key metadata is a separate Admin API operation. The
explicit retry command requires a verified ordinary sender and the original
credential. Study approvals authorize only the original study job.
[Retrieve batch](https://developers.openai.com/api/reference/python/resources/batches/methods/retrieve) ·
[Response headers](https://developers.openai.com/api/reference/overview/#debugging-requests) ·
[Project key metadata](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/projects/subresources/api_keys/methods/retrieve/)

#### OpenAI Responses local keyring handoff

[Issue #140](https://github.com/shmercer/judgmentLLM/issues/140) adds a distinct
local credential source for that same one-shard, cache-OFF Responses study route.
The [installed console](cli-spec.md#openai-responses-local-keyring-handoff)
records the original Secret Service bus ID, unique service owner, item path and
creation timestamp in a private approval. Its keyed verifier binds the exact
selected bearer to the source and existing run scope. The approval and sender
commitments use the existing private store. Audit exports omit the approval,
keyring identity, nonce and verifier. Screened OpenAI diagnostics and eligible
private acknowledgments retain the existing capture policy.

The selection uses the existing in-process encrypted Secret Service exchange
with a single ceiling of ten seconds, shortened by the invocation budget and
approval expiry. Continuation checks the original service identity before
accessing the item and addresses the original item under that unique owner.
A locked or missing item ends the call locally. Changed metadata fails before
secret retrieval, and changed key bytes fail the verifier before provider
traffic. The runner uses the existing desktop-session permissions and trusts
the owner-controlled code, store and desktop session. Recovery across
desktop-session or service replacement is outside this handoff.

The first explicit submit can forward one upload and one create. A subsequent
collection, status refresh or resume verifies the original sender, upload and
create receipts and persisted job binding before key retrieval. A conflicting
batch job ID or a missing batch job ID after local acceptance fails that check.
If acceptance is still pending locally, a fresh process can project the
retained create receipt and then read that job. A missing create receipt,
including a lost acknowledgment after provider acceptance, leaves acceptance
unresolved. The keyring lane stops locally in that case, with no listing,
repeated mutation or automatic retry. The environment-bound lane retains its
original reconciliation rules. Each request through either approval checks
expiry immediately before forwarding.

A later exact campaign needs an independently reviewed approval packet that
records the following details before credential lookup or provider dispatch.

- Approved revision, original run ID, private store, manifest SHA-256, case and
  input scope, provider, exact model and endpoint, and original job count.
- Account or project selected by the owner, credential route and selector, and
  the required original desktop session for the local keyring path.
- Enforced member count, upload bytes, explicit per-member output tokens,
  expiry with offset, and collection byte, row, time, poll and I/O limits.
  Record the separate estimated tokens and spend and the approved operational
  budget. Local request bounds provide no provider billing guarantee.
- Capture mode, private evidence retention and cleanup, and stop conditions
  for mismatch, expiry, budget exhaustion or uncertain acceptance.

Gemini Developer keeps its dedicated V16 keyring approval and original-receipt
controls. The OpenAI handoff has offline installed-console evidence using a
synthetic Secret Service connection and synthetic SDK transport. Anthropic can
reuse the bounded in-process resolver pattern and private approval and receipt
checks after a separate review of its Messages scope and credential binding.
Its installed production gate continues to refuse remote controls. Offline
preparation and inspection remain available. [Anthropic Batch policy](native-batch.md#submission-cancellation-and-recovery)

## Study-scale Gemini Batch

New ordinary native JSON Schema Batch runs use a study preparation on both
Gemini Developer and Vertex AI. A job holds up to 5,000 physical requests or
32 MiB of encoded input by default. Set `--max-job-requests 25000` and
`--max-job-input-bytes 134217728` to raise one or both limits. Preparation runs
offline and splits the exact encoded rows in request order. The resulting
manifest commits the backend and every original job. Keep the saved store
and the original sources for recovery.

Gemini Developer uses `provider: gemini`. It sends each sealed partition to
the Files API and checks the accepted Batch job before collecting its result
File. Set the original `GEMINI_API_KEY` or `GOOGLE_API_KEY` when submitting or
collecting. Vertex uses `provider: vertex` and regional BigQuery input and output.
Set up service-account ADC and the regional dataset once with your Cloud
administrator. [Vertex setup and resource retention](vertex.md#bigquery-resources-for-vertex-native-batch)

Use `batch prepare --json` and save the `data.source_manifest_sha256`.
Use `--gemini-developer-seal` for the Developer manifest and `--gemini-vertex-seal`
for the Vertex manifest. Include the same seal, `--run`, and `--store` in later
remote commands. `batch submit` sends the next job only after each earlier
accepted job has a successful provider terminal state, an exhausted verified
source, and one undisputed scientific member receipt for every sealed request.
A Job can satisfy these checks with keyed member errors. A failed, cancelled,
or incomplete job keeps the next wave on hold. A second process can read the
same named job and resume its collection. An uncertain Developer create stays unresolved when
JudgmentLLM lacks the original named receipt. Vertex can recover a unique
authoritative match under the original project and location.

`batch collect --wait --wait-seconds 300` waits for already accepted jobs.
Add `--advance-waves` to authorize submission of the remaining original jobs.
`--wait-seconds` accepts up to 86,400 seconds. For a large transfer, set
`--deadline-seconds` to a longer per-pass deadline within that overall wait.
With `--progress-jsonl --json`, progress appears as JSON lines on stderr and
the final envelope stays on stdout. Read `batch status --original-job-offset`
for later pages of original jobs.

`results provenance --json` publishes a named V5 audit. Its
`results_r.csv` preserves IDs and category labels when read with
`colClasses = "character"`. Use `jsonlite::stream_in()` on `results.jsonl`
and the audit's member and job companions to reconcile scientific rows, source
jobs, and usage. Join by stable IDs such as `request_uid`, `attempt_id`, and
`task_id`. File or BigQuery row order can differ from input order. Downstream
rubricLLM and pairwiseLLM integrations can use the same wait and export commands
with their chosen backend seal.

### Saved-run retry

New ordinary managed Responses, Messages and Gemini Developer Batch runs
can authorize one extra physical attempt per original request. Automatic
retry is off by default. Use `batch prepare --automatic-retry` to seal the
opt-in. Explicit and automatic retry share the same allowance.

| Saved route | Explicit eligibility | Automatic eligibility when opted in |
| --- | --- | --- |
| OpenAI Responses | Verified keyed member expiration | Verified keyed member expiration |
| Anthropic Messages | Verified member expiration or typed eligible `server_error` | Verified member expiration |
| Gemini Developer | Verified keyed terminal RPC status 13 or 14 | Verified keyed terminal RPC status 14 |

The original source must have settled under the saved credential and job
scope. Successful members, partially successful scientific groups and
ambiguous or missing evidence are ineligible. An explicit research-ID
selection must name every member of each affected physical request.

Use the [CLI walkthrough](cli-spec.md#retry-a-saved-ordinary-managed-native-batch)
for preparation, saved-run discovery, complete inspection paging, dispatch,
fresh-process recovery and verified result cuts.

Use `--pair-uid` for comparative occurrences and `--item-id-file` or
`--pair-uid-file` for a larger selection. A request UID selects its whole
physical group. With no IDs, the first explicit selection includes every
eligible request. Repeating an accepted selection recovers its own operation.
Use `new` for a later disjoint selection after the active operation settles.
Inspection and outcome lookup work without provider credentials. The
inspection envelope includes original scientific and physical denominators
and a cursor for the next page. The first page checks the evidence and
builds a private temporary index outside the run. Later pages reuse that
snapshot. Open the first page again if the evidence changes or the
temporary index expires.

Ordinary resume and `batch collect --wait --advance-waves` continue the
active retry selection before looking for an opted-in automatic selection.
`batch retry --action resume` continues the saved operation and its original
explicit or automatic policy. Ordinary collection settles accepted jobs.
The operation outcome reports accepted, unsent, uncertain, failed, and
fenced requests. A terminal job without results retains its verified job
disposition and reports zero member receipts when none were collected.
Unreported usage and actual charges remain unknown. Gemini reports cache
generations created for the operation separately from shared resources it
reused, including confirmed resources without a File upload binding.
An uncertain upload,
cache create or Batch create holds its original operation for reconciliation.
Keep the original credential for any remote continuation. When Gemini cache
is enabled, the retry must use the original sealed prefix and a verified
run-owned generation with enough lifetime. A bound File with insufficient
remaining lifetime awaits checked reconciliation.

Use `--scope original` to reopen the original audit and `--scope cumulative`
to reopen verified retry results. Older named-cut calls remain available.
The current Gemini retry seal adds explicit authority at preparation.
Existing G2 Gemini Developer seals continue to support original recovery and
verified candidate inspection. They lack the retained proof of retry
authority required to dispatch through this release. The Vertex retry gate
is unchanged. Authentic provider replay requires separately authorized
qualification. [Gemini qualification protocol](gemini-batch-retry-qualification.md)

## Historical Gemini Developer Batch preparation (V15–V19)

RunSpec V3 with Gemini Developer `models.generate_content` and `batch_native`
supports local `validate`, `plan`, `batch prepare` and `batch status`. Use cache
off and non-strict capabilities. Use `text`, `auto`, or one of the explicit
native scopes below. Local model-path and sampling checks apply
even to empty inputs. `plan` reports counts. `templates preview` shows a rendered
prompt. `templates preview --prepared` offers a bounded, credential-free
inspection of the exact initial request for the native comparative scope below.
Preparation accepts the existing full and minimal
capture policies and reports serving capability, tokens and price as unknown.
[Preview contract](cli-spec.md#offline-prepared-request-preview)

Use a separate schema-4 store directory for V15 and keep it exclusive to
V15-aware binaries. An older binary can misinterpret an interrupted preparation
that has a marker but no published manifest, and can locally cancel it. Store
schema 4 alone provides no forward compatibility.

V15 seals the prepared inputs, local Batch context and immutable shard index.
The context records the reviewed google-genai 3.5.0 and httpx2 2.16.0 wire scope.
Local status reports zero accepted jobs. The inherited registry state
`submitted` records a local seal for this format. V15-aware controls reject
submission, refresh, collection, resume, stop, cancel, retry and export before
opening a writer. Explicit mock controls also fail on local status.
Any preparation targeting an existing V15 run ID is rejected before adapter
setup or writable registry access.

Use `open_prepared_run` to verify a complete V15 seal against unchanged
original inputs. It opens the registry read-only and regenerates the prompt,
request and keyed LF row, then checks member identity, shard boundaries and the
index. SQLite index fields must agree with their typed receipts. Full capture
verifies retained bytes. Minimal Python-origin preparation
requires the original compatible RunSpec at reopen. Interrupted preparation
requires a new run ID, and V15 accepts no snapshot authorization.

The internal compiler emits a keyed UTF-8 JSONL row from a typed V3 request.
It uses the protected Gemini V6 representation with a separate Batch context
and leaves unset generation controls omitted. Text and non-strict `auto` use
local assessment instructions. A private native-format fixture embeds the
Google REST JSON Schema fragment in `request.generationConfig`. The cold SDK
probe uses synthetic HTTP and checks file upload bytes, the create path and
`batch.inputConfig.fileName`, and fields lost between raw GET and the SDK view.
Remote operations and durable result integration are later work.

The private GET probe bounds raw Job and File responses before SDK conversion.
It keeps raw `done` independent of Batch state and retains only `requestCount`
from Batch statistics. It matches server-assigned names exactly within a local
path-safe bound. The SDK's narrower caller-chosen upload naming rule is a
separate contract. A File digest is compared only for an explicitly uploaded
File with an expected digest. The isolated named download checks the SDK's media
URL and bounded delivery of opaque synthetic bytes without a metadata lookup.
The reader accepts fixture streams that opt into prompt cancellation on advance
and keep potentially blocking teardown in cancellation-safe close calls.

The private result-row projector admits one delimiter-free UTF-8 record up to
65,536 bytes for an expected key. It uses the candidate-bearing response shape
recorded in Google's Batch cookbook. Unsupported envelopes leave the member
unresolved. The reverse-order fixture exercises existing Gemini interpretation
and counts usage once per key across two detached task contexts.

The [Developer Batch guide](https://ai.google.dev/gemini-api/docs/batch-api#input-file)
establishes the keyed input wrapper, original-key attribution, and response or
status output. Before integration, confirm the accepted MIME and framing, REST
generation fields inside uploaded rows, exact success and error nesting, and
which Operation fields bind the accepted job to its model, input, output and
counts. Establish generated File identity, immutability, exact size, download
and expiry semantics. Verify how to bind a returned upload name and content
digest to the original intent after a lost acknowledgment, and which operation
identifier can authoritatively recover a lost create. Durable upload also needs
guards for the original session URL and SDK chunk retries. Serving admission
needs model-specific bounds on framed rows and result files. Serving support
and recovery authority remain unverified by the compiler and SDK fixture.

## Gemini Developer Batch synthetic lifecycle

`batch prepare --enable-remote` and `prepare_batch(..., enable_remote=True)`
seal execution intent as V16 in a dedicated schema-4 store. V15 is the default.
Keep V16 roots exclusive to V16-aware binaries and use a new run ID after
interrupted preparation. Reopen verifies unchanged originals, the exact
original spec for Python-origin minimal capture, and the sealed crosswalk.
Remote controls require either the configured-credential seal or the Linux
keyring route described below. Remote cancel remains disabled. Status, local
stop, and local result and audit exports are available for sealed V16 runs.
The SDK and HTTPX pins are google-genai 3.5.0 and httpx2 2.16.0.

V16 accepts non-strict text or `auto` with the Gemini JSON Schema selector.
Both compile to text with `generationConfig.candidateCount: 1`. V16 also
supports the explicit native rubric scope below. Use cache off and default
concurrency. The seal commits whether `max_output_tokens`
was supplied. The assessment scope is independent or explicitly grouped
ordinal scoring and forced-choice pairwise judgment. Local bounds are 16 members and 16 MiB of
input per shard, 1 MiB per control response, and 64 KiB per result File.

The fixture sends one upload start and one offset-zero finalize. The pinned
SDK's upload helper chunks at 8 MiB and internally retries, so the synthetic
adapter uses explicit guarded HTTP for those two calls. Uploads stream an
owned copy of the original sealed input from a private temporary file.
Create and named reads still cross the SDK. Exact uploaded bytes, both canonical digest
encodings and the verified original File bind create. A mutation receipt is
published at verified raw EOF before conversion or awaited close. For HTTP 200
create and finalize, receipt publication also precedes diagnostic writes. Missing
acknowledgments stay unresolved. Only explicit submit starts an unregistered
mutation. Resume repairs a retained receipt and reads the original job.

| Fixture exchange | Required proof from HTTP 200 |
| --- | --- |
| Upload start | An empty body and one admitted session URL |
| Upload finalize | Final status and the exact named File acknowledgment at EOF |
| Input File | Matching name, `UPLOADED`, exact size and an affirmative canonical digest |
| Create | Named Operation acknowledgment at EOF with no conflicting identities |
| Named Job | Original Job, model, input and member count, plus consistent state and terminal evidence |
| Generated File and media | Matching named File, `GENERATED`, bounded size, exact bytes and natural EOF, followed by both confirmations |

A well-formed omission leaves proof pending. The guard rejects redirects,
unexpected success statuses, partial framing and contradictions. Mutation
HTTP rejection leaves the intent unresolved. Named reads keep 404, 408, 410,
429 and server errors pending. The guard classifies rejected reads from the
status and applies success framing to HTTP 200 only. Rejected streams close
unread, and already buffered bytes count against the invocation. Echoes of
the private upload-session path are screened in control and result bodies,
including decoded output and replay, before body hashing or retention. Response
cookie headers are stripped. Values held in memory screen request IDs, proof
headers and nested response bytes. Cookie headers and values have no durable
evidence representation.

Collection checks the raw Job, File, media, File and Job in that order under
one invocation deadline. Truncation fails. Physically received bytes and raw
advances, including EOF and empty chunks, are charged once. A final admitted
step can settle within the deadline. After the earlier reads, a 400-byte File
for two sealed members needs 393 remaining steps and 2,097,552 remaining bytes.
That reserves one dispatch and up to 128 advances for each of three exchanges,
one screening setup and up to four screened records, one import, and two
1 MiB control bodies in addition to the File. An unfit reserve spends no durable
admission. A fitting reserve is debited immediately before dispatch. Three
stalled admissions fail the source, including admissions interrupted before
dispatch. Only new verified frontier or first retained EOF resets the allowance.
Deadline or caller cancellation stops publication of new source proof or sticky
failure. Owned cleanup completes before unlock. A new invocation can record a
three-admission failure before admitting further media.

The single File commits its complete screened keyed sequence before import.
Verified EOF with missing members stays pending. A proven keyed provider error
settles its member with unknown usage. In full capture, a screened RPC code 13
row with the exact message `Internal error encountered.` can publish that
message and member key in a private artifact reference under
`batch/gemini-row-diagnostics/<source-id>/<member-key>.json`. Collection publishes
the reference after verifying the source proof and before projecting that
member. The source ID binds to the accepted job. The canonical row, EOF proof,
member receipt, and exports use the code-only evidence. Minimal capture omits
the private reference. Full capture can repair a stored row at its original
position. Minimal capture rechecks the same source. Each
invocation records its first eligible source before the prelude. The next
invocation starts after that mark and wraps in sealed shard order. Pending
or failed preludes can yield to ready siblings. One source claims collection,
including across both resume passes, and at most one media admission is recorded.
Wait uses accepted jobs and preserves the original job through deadline and
cancellation.

An owned carrier fact binds new fixture controls to the run and its exact
manifest. HTTP facts commit to that earlier fact, including when the fixture
uses the Developer wire origin. Named audit V4 reopen checks the carrier and
HTTP link at the original cut. Older controls without this link retain their
original representation and carry no new carrier assertion. A legacy private
Developer scope file cannot establish carrier provenance for execution or
audit. Reopening a named V4 audit for comparative or rubric Batch checks the
JSONL job and operation records and selected source marks at the original
event and fact cut.
When active WAL requires a private registry snapshot, run lookup and audit
verification select scratch outside the resolved store and skip unusable
default paths, including symlink loops. If no external scratch directory
is available, reopening fails before creating a snapshot.
For each accepted shard, the original named create receipt must match its
projected acceptance and bind the exact sealed input File and member count.
Each saved member receipt must match that accepted Job, its observation by
the event high-water mark, and its screened position in the Job's output
File. An earlier cut for an unsubmitted shard can still be reopened after
that shard is accepted. Synthetic evidence establishes no serving
compatibility or activation authority.

The internal Gemini audit distinguishes missing or unreadable members, unsafe
content, length mismatches, and digest mismatches. The public
`results provenance --bundle-id` command reports these as
`durable run integrity or storage operation failed`.

### Direct grouped rubric result File boundary (issues #221, #114 and #103)

The planner and sealed admission agree on 16 members and 16 MiB of input
per shard. In the offline Developer-wire witness, 16 grouped requests
upload 33,271 bytes in one shard. The explanations produce a 66,448-byte
result File with a largest framed row of 4,153 bytes. The first limit is
the aggregate 65,536-byte result File ceiling. The collector rejects the
named File metadata before a media admission or read, and a fresh resume
keeps the same accepted job and failure.

The 64,416-byte control first exercises an unfit 420-step invocation, which
leaves the media admission ledger empty. A default-budget invocation then
imports one physical member. A fresh process resumes from the original
create receipt, verifies the same screened File, and completes all 32
trait results with 16 usage records. The test checks exact retained rows
and reopens the earlier partial audit. Each case uses one synthetic create.
[Offline boundary witness](../tests/test_gemini_direct_collection_envelope.py)

V16 retains its 65,536-byte File ceiling. The private V17 preparation
opt-in seals a 131,072-byte aggregate File ceiling for a single ordinary
rubric shard on the Developer-wire fixture route. This doubles the small
media allowance to cover the 66,448-byte witness with room for larger
explanations. Known File lengths are checked against the sealed ceiling
before reading media. An unknown length reserves that ceiling and the
bounded read still enforces it. V17 uses distinct File and EOF evidence
tags in the existing journal and audit format. The original create
receipt, byte and row proofs, and replay rules still apply. Preparation
rejects a second shard before publishing the manifest.

The fixture resumes the 66,448-byte File with known and unknown lengths,
and rejects a 132,896-byte File in both cases. The 64 KiB row limit, the
32-physical-record scan limit and the invocation budgets still apply.
Default execution preparation and Linux keyring admission use V16. The
configured route can explicitly seal the expanded V18 envelope below.

### Explicit native rubric output

V15 preparation and V16 execution-intent preparation accept RunSpec V3
rubric scoring with the exact `gemini-3.5-flash-lite` and `gemini-3.8-flash`
model IDs, `prompt.structured_output: native`, and
`prompt.native_mechanism: gemini.generate_content.response_json_schema`.
Use `grouping: independent` or `grouped`. Score-only requests use
`output_order: together`. With `execution.explanations: true`, `together`
places each explanation in its score object. `scores_first` and
`explanations_first` order the two required root arrays in the prompt and in
the schema's `propertyOrdering`. Both arrays identify entries by `trait_id`.
The original Issue #39 explanation templates request one sentence per trait.
A separate template that includes `{{ exemplars }}` can use scored references
with optional human rationales. With explicit thinking or a separate explanation
order, the specification seal preserves exemplar annotation key order for exact
reconstruction. Omitted-thinking `together` runs retain canonical specification
encoding. Use `execution.cache_policy: off`, omit temperature, top-p, tier and
account scope, and leave `strict_capabilities` false.

The existing output commitment records unknown native support and a
qualification probe for the exact model. Keyed upload rows carry
`generationConfig.responseMimeType: application/json` and `responseJsonSchema`.
The projection preserves ordered string labels. The rubric independently binds
numeric codes. Canonical local result validation still applies. Explicit native
mode fails on incompatible settings or projection errors without a text
fallback. The seal and original inputs govern regeneration on reopen and
submission, including the exact model and request bytes.

The Issue #39 fixture covers one grouped request and twelve independent
requests for each output condition and model. It compares prompts and canonical
schemas with the archived previews and checks the synthetic upload and keyed
result lifecycle. Both separate orders are also available for configured V16
execution. The screened assessment preserves the order of the returned JSON
text, while scientific results join scores and explanations by trait ID. The
installed CLI fixtures verify that an out-of-order response remains observable
as returned. Actual provider adherence to the requested order awaits live
qualification.

### Thinking levels

Use `generation.reasoning.effort` for the exact models above. `gemini-3.5-flash-lite`
accepts `minimal`, `low`, `medium`, and `high`. `gemini-3.8-flash` accepts
`low`, `medium`, and `high`. The documented defaults are `minimal` and
`medium`, respectively. Omission leaves `thinkingConfig` absent. An explicit
level, including the model's default, seals a distinct requested setting,
request identity and JSONL row with the REST enum at
`generationConfig.thinkingConfig.thinkingLevel`. The SDK carries the compiled
file bytes. The seal records the requested controls and offline capability
facts in its generation section. Reconstruction binds the explicit intent and
REST enum in a version 1 Batch reasoning policy inside the V6 output commitment.
The prepared member receipt and the shard's versioned membership digest bind
that output commitment to the member key. Reopening and upload reconstruction
compare the recomputed commitment even when the keyed request bytes match.
Omission keeps the historical member and shard digest format and the original
output commitment digest. An explicit output cap is limited to 65,536 tokens
when a thinking level is set. Thinking modes,
`none`, `xhigh`, `max`, budgets and thought summaries are outside this scope.
Configured V16 execution uses the same compiled fields. The documented
defaults can be requested explicitly. Omission leaves the choice to the provider.
[Gemini thinking guide](https://aistudio.google.com/docs/thinking?generate-content=true) ·
[GenerateContent API reference](https://aistudio.google.com/api-reference/generate-content) ·
[Batch input file guide](https://aistudio.google.com/docs/batch-api#input-file)

### Native comparative preparation

The exact Developer GenerateContent models `gemini-3.5-flash-lite` and
`gemini-3.8-flash` also accept offline native comparative preparation in V15
and V16. Start with the [original #39 comparative configs](../examples/study-native/sources/cj/README.md).
Use `execution.mode: batch_native`, `grouping: independent`, `output_order: together`,
`structured_output: native` and `native_mechanism: gemini.generate_content.response_json_schema`.
Use forced choice with explanations and ties disabled, cache policy `off` and
non-strict capabilities. Omit tier, account scope, temperature and top-p.
Omission is the original reasoning condition. The same documented thinking
levels are available for native forced choice. The study's explicit 2,048-token
cap is retained.

Each keyed GenerateContent member sends one criterion and a JSON Schema with
one required `winner_id` and the two presented essay aliases. The original
pair and item IDs stay in the sealed occurrence crosswalk. Original, reversed
and repeated presentations each have their own member and attempt. Native
projection errors fail preparation. `native_comparative: true` seals this
scope. Comparative execution uses the configured-credential route for an
eligible single V16 job. The private synthetic SDK fixture also exercises
submission and recovery from the original receipt across multiple jobs.

The fixture requires one completed candidate with one final assessment text.
Contradictory or unsupported completion evidence, blocked or incomplete
candidates, and invalid winner JSON yield no winner. Optional top-level
`response.modelStatus` is output-only metadata and has no effect on the
assessment. Collection omits the field and its freeform message from retained
evidence. Rows containing it use the screened representation and carry no
original-row digest. When resuming a previously screened File, a row keeps
its earlier unsupported-output classification only if that projection matches
the committed member digest and the entire File proof still matches.
The reported winner maps through the sealed presentation. Probabilities and
confidence remain missing.
Attributable usage is recorded once per physical member across collection and
replay. [Installed CLI and R checks](../tests/test_gemini_comparative_batch_cli.py)

### Configured credential execution

The `developer_configured_v1` route uses the public V16 execution-intent
seal with the original configuration and inputs. It admits one native JSON
Schema job for either of the two models above, with ordinary rubric scoring
or independent forced-choice comparisons. Both accept the documented thinking
levels above. Rubric requests with explanations can use any of the three
output orders. The separate Linux keyring route retains its original settings
scope. Multiple shards, frozen-source overrides, scientific retry and remote
cancellation stay gated. The V16 cap remains 16 members
and 16 MiB of keyed input, with a 64 KiB aggregate result File limit.

Historical preparations used `--gemini-expanded-result-file` with
`batch prepare --enable-remote` to seal V18. It accepts the same native rubric
and independent forced-choice comparative settings and requires exactly one
job. The input limits stay at 16 physical members and 16 MiB. The result limits
are 131,072 bytes per File, 65,536 bytes per delimiter-free record and 32
physical records per scan. V18 requires the configured Developer route and uses
File and EOF evidence V2 within audit V4. Prior V15, V16 and fixture V17 seals
and named audit cuts retain their original meanings.

Known File sizes above the sealed ceiling fail before requesting media. When
the size is absent, admission reserves the entire File ceiling. Reads require
valid HTTP framing and matching supplied lengths and checksums through EOF.
Each invocation keeps the existing deadline, byte and physical-step accounting,
with at most one admitted media transfer and at most 128 stream advances per
response. The collector holds the bounded File in memory, screens its records
and reconfirms the original Job and File before committing EOF. An oversized
frame is excluded without an attributable result or usage. Verified siblings
remain collectible. A tight invocation budget can report
`collection_budget_unfit` before requesting media.

A fresh process can reread the same named File from byte zero after an
interrupted transfer, and use the screened EOF and saved member checkpoint
after partial import. Already committed physical usage is counted once. The
installed offline fixtures collect 74,848 bytes for rubric scoring and
77,856 bytes for comparative scoring with 16 members each. An existing V16 or V18 job stays under its original seal.

Historical preparations used `batch prepare --enable-remote
--gemini-stream-result-file` seals V19 on the same rubric and comparative
routes. V19 accepts one job of up to 16 members with at most 16 MiB of
input. Collection admits one result File up to 8 MiB, up to 32 physical
JSONL records, and at most 512 KiB per delimiter-free record. A frame above
that limit fails the source because the collector cannot screen it. The
input and output ceilings apply independently. Larger inputs and multiple
jobs remain outside this route.

V19 uses the documented Developer media GET for the File named by the
original Job. A File size, provider checksum, or HTTP Content-Length is
required. The collector checks every declared length and checksum, reaches
EOF, closes the stream, and reconfirms the Job and File before writing File
EOF evidence V3. It reads at most 640 media advances, including EOF, within
the invocation byte and deadline budgets. With no File size the step and
byte reserve covers the full configured ceiling. Each transfer holds one
bounded frame and stages only screened frames in one private temporary
file of at most 8 MiB. Scratch is discarded on exit. Minimal capture keeps
its existing hash-only durable response evidence. File and EOF evidence V3
use the existing audit V4 and named verification checks.

The reserve check reports `collection_budget_unfit` before requesting media
if the remaining steps or bytes cannot cover the pass. A pass that runs out
of time also reports this code. An interrupted transfer
can be read again from byte zero under the same Job, File and bound
credential. A fresh read compares any saved screened EOF proof before importing
more members. Each pass admits one media transfer. After three admissions
at the same frontier without a new EOF or member checkpoint, V19 pauses
automatic collection and reports `collection_retry_download_required`.
The original Job is still accepted and the source is pending.

Use a fresh `batch collect --gemini-retry-download` with the same store,
run, V19 seal and configured credential to admit one download at that
frontier. The retry is journaled against the preceding admission. Another
interruption leaves automatic collection paused. A verified EOF or member
checkpoint restores the usual automatic allowance. Older V19 runs that
recorded `collection_no_progress` at the same frontier support the same
explicit retry. The original receipt, Job, File, source integrity and local
stop checks still govern collection.

A row-limited pass can require another complete download of the same File.
Leave the result-row budget at its default to import the whole verified
File in one pass.
[Google’s Batch download flow](https://ai.google.dev/gemini-api/docs/batch-api)

The first explicit submit binds the selected Developer API key source and
value to the run and the seal under executor ownership. The private verifier
uses a random nonce and a keyed MAC. The carrier fact only carries its
commitment. The guarded transport applies that binding to each upload,
create, and named Job, File and media request. The Developer key scopes the
provider account. An unrecognized credential or a source change stops before
dispatch. No key value is retained. The receipt links the original create to
the carrier and the exact verified upload File. Reads of accepted work also
require the original named create receipt to match the projected acceptance.

A later explicit submit may continue from a verified upload acknowledgment
if there is no create intent. An acknowledged create is recovered locally,
including after interruption before it was projected. A create intent with
uncertain acceptance stays unresolved and never forwards a second create.
The original Job and generated File govern partial collection and usage
reconciliation. Audit V4 reopens against the original cut without resolving
credentials. This route has installed CLI and R evidence with independent
synthetic credentials and transport. These checks verify the exact SDK upload
bytes and screened collection. Serving compatibility awaits live qualification.

[CLI commands](cli-spec.md#submit-and-recover-with-a-configured-gemini-credential)

### Developer wire fixture and live admission

The installed CLI has an explicit GNOME Keyring path on Linux for one V16
shard. The keyring runtime is opt-in through the `gemini-batch-keyring` extra.
The [local approval command](cli-spec.md#gemini-developer-batch-execution-intent)
acquires executor ownership in a private owner-only store and verifies the
exact manifest SHA-256, original inputs and absence of earlier grants or
operations before looking up the single unlocked `provider=gemini` entry in
GNOME Secret Service. It records a private grant for `submit`, bound to the
Developer route, run, seal, store identity, selector, keyring item identity and
exact selected key. Approval selects the item once. Subsequent controls address
that item by its original object path on the same session bus and service
owner, with its creation timestamp checked before fetching. Secret retrieval
uses an encrypted Secret Service session inside the runner process. One
ten-second deadline covers connection, authentication, Hello and all bus I/O
under the locked Jeepney 0.9.0 runtime. Approval performs zero provider calls.
The key scopes the Developer request without a project ID.

Approval records a carrier ledger commitment to the grant. The private grant
retains a random nonce and a keyed verifier. Submit reopens the original inputs
under executor ownership and rechecks the current selected key against the grant
and carrier before dispatch. First submit initializes the sealed SDK and HTTP
client locally before recording the upload intent. A missing or incompatible
runtime leaves the existing approval available for explicit submit after repair.
The first durable upload intent consumes the grant
for that invocation, including when the process exits before dispatch. An
interruption between grant publication and carrier commitment leaves the run
without usable approval. The create receipt names its carrier. These checks
assume an intact registry and append-only ledger. Audit exports carry the
blinded commitment and receipt link and omit the nonce and key verifier.

Only the invocation that consumes the approval can allocate a create. A missing
acknowledgment leaves the create unresolved. Collection, refresh and resume can
read only the job established by its original receipt. A changed session bus
or Secret Service owner blocks further credential retrieval. A checkout grant
with a pinned item can serve the installed CLI in the same store and session.
Earlier grants without a pinned item can project retained receipts locally.
Installed preparation, credential-free status and the sealed path have
synthetic evidence. The earlier private smoke observed credential-scoped create
and the named REST media read.
An independently reviewed and separately authorized end-to-end smoke through
this entry is still required for live qualification.

The guarded Developer wire fixture uses the exact Developer API origin and
v1beta route through the pinned SDK with a synthetic HTTPX transport, one SDK
attempt and redirects disabled. Recovery projects a retained acceptance and
reads the named job. A missing or contradictory create acknowledgment remains
unresolved when it cannot establish the original job. Recovery never sends
another create.

The SDK and live transport verify certificates and hostnames using the bundled
CA roots. Ambient certificate paths and TLS key logging settings are ignored.

Developer collection uses the exact `/download/v1beta/{name}:download?alt=media`
REST route on `generativelanguage.googleapis.com`. The Job and generated File
must match before and after the bounded read through EOF. The File name and
`GENERATED` source are required. Missing File size or SHA-256 yields a warning.
Supplied size and SHA-256 must match the bytes. The checksum is compared in
memory, and the EOF audit can record that the comparison passed. It records an
observed length and local digest only when the entire original is eligible for
exact capture. Otherwise replay compares the screened rows and typed diagnostics
under the same Job and File binding. When the provider omits both checks, media
requires HTTP framing that distinguishes a complete message from a dropped
connection. Live result import is unqualified.

The Developer scan permits up to 32 physical records per File. It screens the
whole File before any member settles. Malformed lines, missing or unknown keys
and invalid keyed envelopes become bounded diagnostics. An unambiguous sealed
top-level key can establish a conflict even when its nested payload is malformed.
Conflicting copies are excluded and identical copies settle once. Independently
valid members after a bad line still settle. Keyed provider errors and invalid
assessments use the existing member results and usage path. Missing members remain unresolved.
Credential-echoing live rows are withheld before hashing or settlement. Other
rows can settle after transfer and framing checks pass. An offline audit replays
the committed, screened representation without loading a key.
Row issues produce a partial outcome without automatic retry. The audit records
sealed keys for attributable issues and counts for unattributable lines. It
retains no raw rejected rows. Earlier Developer records with raw checksums in
the File binding or raw digests on withheld scans fail validation. Existing
non-Developer fixture evidence remains readable.

### Managed original-only recovery

A collect-only wait on a managed OpenAI Responses or Anthropic Messages
run with provider-capacity scheduling can return as soon as accepted jobs
are settled and no submission still needs reconciliation. If prepared jobs
remain unsent, the run stays partial and the collected results are available
to save. An explicit advance is required to start additional jobs.

For a managed OpenAI Responses or Gemini Developer Batch, use
`batch collect --original-only` or `batch resume --original-only` on the
saved run. The original job identities and receipts remain required. The
operation reads only accepted original jobs and cannot be combined with
`--advance-waves`. On Gemini, an unresolved create stays held while other
identified original jobs can be collected. A short advancing wait can stop
before admitting a new create so a later explicit advance can use the saved
upload. A create already forwarded without a receipt remains unresolved.

Anthropic original-only collection retains its existing meaning. An explicit
`--advance-waves` can send eligible original jobs while scientific retries
remain excluded.

An OpenAI Responses Batch success can carry an opaque, lowercase UUID-shaped
`response.request_id` with a `4` or `9` in the version position. The collector
accepts these observed forms for that field and still binds the result to the
original job and sealed `custom_id`. It applies the ordinary credential screening
before retaining the row. Use the corrected backend when resuming a source
with an unread row carrying the `9` form. A withheld cursor entry from a previous
reader does not identify the original row bytes. If a row at that position
now screens successfully and cannot reproduce the saved prefix, collection
holds the source as a conflict. Earlier verified results remain reopenable.

A managed OpenAI collection error can include
`data.batch_collection_diagnostic` with schema version 1 and a fixed
`code` for the failed check. A disconnected download returns partial with
`batch_stream_interrupted`. A later collect verifies the original source
and the saved prefix before accepting further rows. Framing, binding,
screening, prefix, EOF and storage failures retain the earlier verified
evidence and require inspection. The diagnostic contains no provider payload.
