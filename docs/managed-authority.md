# Managed execution authority

Package E uses one versioned transactional store for new managed runs. The
connection layer is internal to JudgmentLLM. Provider handlers supply verified
facts and perform transport. The R packages use the versioned backend CLI and
verified exports.

## Store and runtime

Managed format v1 expects a private, local researcher-owned directory. The
versioned runtime contract admits native x86-64 glibc Linux on writable ext4
with barriers and native Apple Silicon on local APFS. Both profiles admit
CPython 3.12.15 and later 3.12 patches with SQLite 3.53.1 and later 3.53
patches. The loaded SQLite must provide a serialized build,
the Unix VFS, transaction authorization, WAL, enforced foreign keys and
triggers, and the checked connection controls. Each actual store open still
requires its native volume, trusted ancestry and file identities.

The exact standalone CPython 3.12.16 / SQLite 3.55.0 distribution remains
supported independently. That fallback binds the executable, loaded SQLite
component, SQLite source and complete compile options to the original
qualified distribution. Windows also binds the loaded DLLs and stock
virtual-environment launcher. It checks the native machine and process via
[`IsWow64Process2`](https://learn.microsoft.com/en-us/windows/win32/api/wow64apiset/nf-wow64apiset-iswow64process2)
so the offline install does not rely on environment machine hints.
Use the architecture archive recorded in `authority_runtime.py` for that
installation. Linux ext4, Intel macOS APFS and fixed local Windows NTFS
retain their original native scopes. The Apple Silicon profile passed the
managed authority, installed CLI and both installed public R witnesses on
the standard GitHub-hosted `macos-15` ARM64 runner. A native desktop
RStudio session has its own acceptance checks. Project input and verified
exports can live on a different volume from the active local run.

When selecting the active directory from R, choose a private folder on the
qualified local volume. For example, use
`file.path(Sys.getenv("LOCALAPPDATA"), "JudgmentLLM", "runs")` on fixed local
NTFS or `path.expand("~/Library/Application Support/JudgmentLLM/runs")` on
local APFS. On Linux, choose a private directory on writable ext4 with
barriers. Use the same directory on restart. The CLI accepts this directory
as `--store`. In R workflows the corresponding location arguments are
`run_dir` for rubric scoring and `store` for pairwise Decisions. RStudio projects,
input and configuration files can stay in their ordinary locations.

The exact offline installer accepts a version 2 manifest with
`managed_runtime_profile_id`. It verifies the exact wheel bytes before
installation and calls `judgmentllm installed-identity --managed --json`
in the new environment. The check verifies the installed Python payload
against the wheel record and reports the native profile and archive
identities. A compatible install reports managed installation version 2,
runtime contract version 1, the verified wheel payload and the admitted
platform, architecture, filesystem and actual Python and SQLite versions.
Its archive digest is null. Both R clients still compare the same
reviewed backend payload. Historical version 1 installer manifests remain
available. See
[Install JudgmentLLM for R](install-judgmentllm-for-r.md) for the qualified
platforms and researcher setup.

The managed SQLite file is `authority.sqlite3`. Bootstrap exclusively creates
the stable owner lock, DB, retained WAL and activation marker. It checks
native file and namespace barriers, then records the activation marker's
digest in a checked database transaction. A marker left visible by an
interruption cannot activate the catalog on its own. The original canonical
location, directory, lock, database and WAL identities must match at reopen.
The reserved historical registry filename is a directory in a managed store,
which prevents older releases from initializing a second registry there.

Historical schema 1–4 readers continue on their existing runtime and
connections. Managed schema 5 introduced the authority tables. New stores use
schema 6, which indexes outstanding reservations so admission work scales with
unsettled operations. The original managed schema remains readable through its
exact checks. Opening an existing store performs no schema migration.
Copies of managed authority are not executable catalogs. A verified research
backup or export must have its own read contract independent of activation.

Published exports and historical readers keep their existing verification
paths. An active read across runtime profiles requires an unchanged original
catalog and WAL. Continuing requires checked write and recovery equivalence
on the original location, credential and run state. The Linux candidate
witness exercises both directions between the compatible install and the
fallback, preserving the catalog and retained WAL bytes on read and then
continuing after a process exits during an uncommitted operation.

Managed preparation records the runtime that created the run. Each subsequent
acquisition of original execution ownership records the runtime for that owner
epoch. The private catalog evidence names the admitted profile, verified wheel
payload when available, loaded Python and SQLite versions, SQLite source ID and
compile options digest, and original catalog generation. These records follow
existing creation and ownership events and can be inspected offline. An owner
epoch identifies the environment responsible for its existing execution events.
Acquiring ownership by itself does not establish that a request was sent.
Source installations can report runtime facts without a verified wheel hash.
Unrecorded epochs are visible to the internal reader. The optional write may be
deferred under storage pressure, and earlier runs can lack this evidence.

### Routine runtime updates

Use the existing policy for patches within the tested version family.
Before changing a distributed runtime, first review upstream patch and WAL
notes and record the runtime source and actual loaded versions. Verify the
installed wheel identity on the current and candidate runtimes. Run the
managed authority, storage and export-durability tests on the native volume
and the installed public R witness for each client. For an active store
interchange claim, run the cross-profile test with
`JUDGMENTLLM_MANAGED_PEER_PYTHON` set to the second installation's Python and
the same verified backend wheel installed in both. Review the outcome for
checked interruption, recovery, read-only bytes, and continued transactions
before widening the supported range. Keep the exact fallback available.
A startup probe verifies the loaded features. Native fault tests supply the
durability and recovery evidence for a profile.

XFS and Btrfs need separate native filesystem tests before active use. The
Linux qualification host had writable ext4 with barriers available. The
filesystem checks still reject other active Linux volumes. Testing those
volumes requires native bootstrap, checked WAL commits and crash recovery,
lock and path identity tests, and verified detached publication.

## Connection and execution rules

- New managed originals on macOS bind the canonical store path to the local
  APFS volume UUID and the persistent object IDs and creation times of the
  authority directory and files. The executor lock uses the same identity
  scheme once bound. Current descriptor and locking checks still use the
  running system's device and inode. A reboot can change the device number
  while leaving the saved original recoverable. A historical binding keeps
  its original encoding and digest. If it cannot verify the original after
  a reboot, keep the saved run and seek recovery assistance.
- An identity failure in ordinary CLI controls returns exit 1 and category
  `execution`. The versioned `data.storage_identity` diagnostic distinguishes
  unavailable storage, an unverifiable historical APFS binding, changed
  authority components and an unverifiable executor lock. It carries a
  `schema_version` of 1 and one of `original_storage_unavailable`,
  `original_storage_legacy_binding`, `original_storage_changed` or
  `original_executor_lock_changed`. Use the original storage for recovery.
- Open managed stores only with the authority connection factory. Configure
  the stock SQLite WAL policy before the first authority read. Set
  `SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE`, disable automatic checkpoints and
  extension loading, and enforce the checked journal and synchronous modes
  for every connection, including readers.
- Keep the native descriptors open until after the SQLite connection closes.
  The same process must not open another managed handle set for that DB
  generation. On POSIX an unrelated close on the inode can release SQLite's
  process-owned locks. Never unlink the permanent owner lock, WAL or catalog.
- Use short local write scopes. A checked commit includes an explicit
  barrier on the verified WAL descriptor. On Darwin the managed layer checks
  `F_FULLFSYNC` directly. SQLite's fallback to ordinary sync must not satisfy
  that barrier. A failed transition poisons the scope. Opening a visible row
  later does not give permission to repeat an earlier physical send.
- Preserve the per-run executor lock and owner token across transport, with no
  network call inside a managed database scope. Bind the original executor lock
  identity in the catalog. Grant a live, one-use send permit after the checked
  intent and capacity commit. A later checked reopen can see an unsettled intent
  for recovery, but cannot reconstruct its permit. Report uncertain operations
  under the existing provider and retry contracts. Collection, recovery and
  export never authorize a replacement send.
- Check the WAL before backfill and the DB after backfill. At the admission
  threshold require a bounded non-truncating restart checkpoint. A passive
  checkpoint can copy every frame while a reader still pins the WAL
  generation. Open after interruption only through checked recovery.
- Before dispatch, commit and verify the existing intent in the original
  catalog. Keep bounded logical evidence accounting in that transaction for
  operation fencing and evidence writes under reader pressure. Charge each
  immutable fact once and settle the balance with verified disposition.
  Existing operation balances remain valid on reopen. Neither their aggregate
  nor the advisory future-result estimate is compared with free space to
  issue a dispatch permit.
- Keep recovery ownership headroom separate from response and result bytes. A
  successor that acquires the original executor lock can charge a bounded
  recovery-only ownership epoch while a reader pins the WAL. That epoch
  cannot issue a dispatch permit. When a verified result group settles an
  operation, release both remaining reservations with that group. The current
  internal profile reserves two takeover writes per physical submission.
  Additional takeovers under pressure require the pinned reader to finish.
  A native Batch member leaves the parent job's reservation available to
  other members. Reclamation requires verified job settlement and exhausted
  source cursors.
- Store approved, retained authority content as sealed exact digests over
  bounded chunks. Stage from a local validated source. A stage provides no
  authority until it is sealed and a checked reference binds the exact
  content. Apply the existing provider and capture privacy rules first.
  Optional artifacts, published exports and research archives are projections
  and do not grant execution authority.

Managed `results export` serializes canonical or R-compatible rows from one
pinned result high-water mark. The checked publication records the exact digest
and row count after the projected file has been verified. Reopening an export
checks its file against that identity. Backups reconcile the original scientific
rows, attempts, usage revisions, Batch operation and member evidence, and
historical selections against their pinned snapshot. Projected export files
travel separately from the detached catalog copy.

## Local storage failures

Validate available bytes at the actual destination for known imminent
allocation, including upload spools, managed exports and backups. SQLite
writes consume their existing checked transaction and WAL boundaries.
A verified, identical backup database object, sealed manifest projection, or
Decisions cut object can be reused on the destination. A fresh backup still needs a private
snapshot beside the catalog. Upload and collection spools that copy retained
bytes require space for those new copies.
Space can change between a check and a write. Filesystem exhaustion, quota failures
and SQLite FULL stop the affected write. A failure syncing a committed WAL
invalidates the active scope. A later operation checks the original catalog
before relying on the outcome. Verified earlier groups and cuts remain intact.

Batch collection reuses the accepted provider job and last verified position.
Its results are retrievable only while the provider keeps them. A live
response or provider acknowledgment that could not be persisted may be
unrecoverable. Preserve the checked intent, reconcile against authoritative
evidence when available, and keep unproved acceptance explicit. Neither
freeing space nor repeating a recovery command authorizes resubmission.

## Staging and detached files

- A reserved stage belongs to one admitted physical operation and one
  retained component. Recover the exact validated source for that component.
  Complete groups retained before interruption can be replayed without
  another capacity debit. A short final group leaves no committed partial
  ordinal. If capacity runs out, preserve the original store and the
  already accepted evidence. Reconcile the operation under its original lock
  before admitting further work.
- Incomplete preparation remains closed until the ordinary verification
  and seal commit succeeds. The transient file contexts remove their own
  private scratch files on ordinary exit. After process interruption, a
  private staging file or unsealed catalog stage remains inert. A subsequent
  process does not discover or promote it. Sealed content and saved cuts
  remain retained. Automatic orphan reclamation is disabled pending a
  checked reachability inventory for manifests, receipt links, accepted
  operations and every historical cut. Age or absence from a named-reference
  table cannot establish that a retained object is disposable.
- `runs storage --store <original-store> --json` reports the original database
  and retained WAL file sizes in bytes, SQLite freelist space, free space on the
  volume, sealed object bytes, unsealed chunk bytes and outstanding reservations.
  The file sizes and free space are point-in-time measurements. Retained and
  staged bytes are logical counts within the database and WAL. Private scratch
  files are outside these counts. The report performs no reclamation.
  Compare reports before and after work. Outstanding reservations in the
  report are logical operation accounting. Use the advisory storage estimate
  alongside observed storage, published copies and other volume use when sizing
  a study.
- Select a managed Decisions cut with `results publish-decisions --snapshot
  --destination <directory> --store <original-store> --run <id>`. If output
  publication fails after the retained projection is sealed, use the reported `--cut-id` with the
  original store and an appropriate destination. A separate process can
  reopen a successful research export using `results open-decisions
  --destination <directory> --run <id> --handoff-sha256 <digest>`.
  On Windows, verification compares native file identity and metadata change
  time through open handles, then checks the retained bytes against the cut.
  Projects and input files can stay in their ordinary locations. When a
  destination does not support publishing the export's retained objects,
  publish locally and copy the completed export directory, then verify it at
  the destination using the original receipt digest.
  A process interruption before the retained projection seal can leave a
  logical selection and staged content. Reopening that selection by ID reports
  the missing seal. A new snapshot request selects the current committed state.
- `runs backup` makes a checked copy of a pinned catalog using the SQLite
  backup API. Before releasing the original snapshot, it compares exact result,
  attempt, submission, Batch membership, usage revision, cut and reference rows.
  It then verifies the detached database, foreign keys and retained object
  content before publishing its receipt. `runs verify-backup`
  rechecks the detached database and every retained object's digest using
  the caller's pinned receipt. A backup can contain the retained data from
  all runs in the active store. Keep it private. The active store requires
  its original qualified location and activation binding for continuation.

## Integration and acceptance

The internal Decisions preparation path uses the existing index, transport,
capture and original-input checks. Full-capture sources are verified through
bounded catalog streams. Minimal-capture sources keep the original-input
requirement. A managed bound preparation commits the original catalog
generation using a distinct identity domain. The historical binding digest
continues to use its existing objects and encoding.

Registered Decisions seal preflight, bounded account and invocation facts,
accepted acknowledgments, observations, initial usage and selected Batch facts
share the managed read and write primitives. The shared observation commit
binds retained response and evidence metadata atomically. Managed Decisions
result admission binds the retained response, transport, named answers and
exact normalized group before using reserved capacity. The internal OpenAI
Decisions path checks the registered credential proof before transport. It
admits complete responses, acknowledgment, initial usage and the normalized
group in one checked transaction. This lets a restart recover an admitted
minimal-capture result after the adapter's response buffer is gone. A process
interruption before local admission can leave the original OpenAI operation
unresolved. That operation does not regain permission to dispatch. A selected
cut retains canonical scientific provenance and coverage. It replays exact
normalized results through its result watermark, even after new results or
usage revisions arrive. The CLI can regenerate an earlier export and reopen
it without the active catalog. An initialized managed catalog supports the
offline Decisions preparation identity, seal and proof commands. Public
`runs resume` can also derive final local status from a fully admitted
Decisions run, using its original catalog and no provider credentials.
Managed live and bulk-live OpenAI, TypeSafe and Gemini Decisions use the public
run, sealed start and resume controls. Bulk-live verifies the sealed request quota
and commits each debit alongside its storage reservation and scoring intent.
The scheduler releases each catalog scope before
contacting the provider. Continuation schedules untouched original attempts
after a committed start and preserves ambiguous submissions for reconciliation.
Production retry remains subject to the existing route and account proof gates.

The internal TypeSafe and Gemini Decisions routes use the same atomic
admission and the existing typed provider gates. The checked store can also
retain a definitive typed rejection and its usage and errored result group
after complete response bytes have arrived. A withheld or incomplete
response does not establish acceptance. Explicit retry still requires
the existing account proof.

The internal synthetic native Batch path preserves the exact existing
preparation seal and membership for full and minimal capture. It captures
original operation intent and verified receipts and retains the typed result
sources. After a create acknowledgment is lost, reconciliation can restore the
original accepted job. Verified member admission advances the respective
source cursor in the same checked transaction as its retained evidence,
normalized group and reported usage. Capacity remains reserved until both
sources are exhausted and the exact membership is settled.

An ordinary managed Batch collector can reuse a checked repository scope
for locally available records and admit a bounded source prefix in one
reserved WAL transaction. Streaming collectors gather complete rows in
memory ahead of the checked scope, and release the repository before waiting
for provider reads. Each admitted member's cursor step, screened evidence,
scientific results, usage and reserve debit share the checked commit.
A rejected member stops the prefix and reports the failure. Recovery reads
uncommitted members from the original accepted job or verified retained source.
Before a reserved result transaction, the writer checks live WAL size and can
try a checked non-truncating restart ahead of the new-work admission threshold.
The next write on the same connection can recycle the WAL. A pinned reader
can delay recycling while reserved writes continue. New admissions still
require the existing checked restart to finish.

Anthropic duplicate-response checks use a bounded set of response IDs from
the owned run's checked receipt snapshot and the current prefix. At the
memory bound they use the catalog receipt query for subsequent members.

Managed OpenAI and Anthropic `batch prepare`, local `batch status` and local
stop use their scoped adapters and scientific indexes. Local stop records a
checked scheduling stop and retains the original seal.

The Linux single-shard OpenAI Responses study route uses the existing
`batch approve-openai-submit` control. Approval retains the original provider
proof and adds a versioned binding to the verified managed catalog generation.
The checked transaction records each explicit send intent and its evidence
reserve before the SDK may upload or create. Established historical approvals
retain their original registry scope.

For this route, public poll, collect and resume reconcile existing intents and
can admit results for the original accepted job. Collection checks the pinned
terminal file roles, commits each result with its usage and cursor, and keeps
capacity reserved until verified exhaustion. An interrupted upload by itself
can recover the original remote file. Recovery leaves the create step
undispatched.

Ordinary native OpenAI Responses and Anthropic Messages Batch use the
existing explicit submit control to bind the original account and catalog.
They verify and stream sealed inputs from private temporary files. Collection
looks up each returned member by key and commits exact science, physical usage
and cursor progress together. On a wave run, an explicit submit or
`batch collect --wait --advance-waves` can send the next sealed job after
verified predecessor settlement. Poll, collect and resume can settle known
jobs. Ambiguous ordinary create acknowledgments remain held under the original
provider rules. These ordinary controls use their own account predicates.
The private OpenAI comparative approval keeps its independently issued budget
requirement.

Configured Gemini Developer Batch uses the original V20 native JSON Schema
seal for single-job and partitioned rubric and comparative runs. Set the same
configured credential and supply the seal with each remote control. Explicit
submit binds that credential to the original managed catalog. An admitted
upload can resume from its named File receipt. A lost upload or create
acknowledgment without the checked receipt leaves that operation unresolved.

Gemini collection pins the accepted job and generated File, screens the
stream through EOF, and commits each member's scientific results, physical
usage and cursor together. Full capture retains approved File evidence.
Minimal capture retains the index and screened digests and checks a fresh
read of the same File when resuming an incomplete pass. An explicit submit
or `batch collect --wait --advance-waves` can advance a partitioned run
after successful terminal status and complete predecessor member admission.
Managed Gemini keyring and Vertex execution, unsupported provider retry
routes, and ordinary managed remote cancellation remain gated.

`results provenance` publishes the existing provider-specific Batch audit from
a pinned managed snapshot. Save its bundle ID to reopen the checked companion
files, including earlier cuts after later admissions. The original catalog
records the audit manifest and companion digests. Managed retry dispatch
binds the original seal, verified terminal evidence, selection, planned
physical partitions and original credential under the run owner. A retry
uses the same one-use send safeguards and the shared one-attempt allowance.
An uncertain send must preserve its recorded authority state and await
receipt reconciliation. [Saved-run retry](native-batch.md#saved-run-retry)

Ordinary Anthropic retry uses the existing verified failure selection and
the original credential and create proofs. The explicit retry control binds
the selected second attempts to the named original audit before sending a
new job. With a saved multi-job selection, explicit retry advancement waits
for checked predecessor settlement. Ordinary collect and resume can settle
already accepted retry jobs.

Ordinary OpenAI Responses retry requires a verified expired original job and
eligible original members from its named audit. The explicit retry control
binds the selected attempts to the original account and saved partition.
Recovery checks the exact existing upload or create intent. Only explicit
retry controls can send an eligible successor, after verifying the applicable
predecessor release and remaining job capacity.

Requalification uses the same focused suite on the exact candidate build
and supported filesystem under an ordinary user. Exercise missing and
replaced names, unconfirmed activation/commit, real process interruption at
checkpoint, clean close, checked WAL reuse, reader contention, evidence
backpressure, historical compatibility and a complete checked backup. The
coordinated release additionally requires the A1–A11 installed public R and
RStudio workflows, exact common artifact and native runtime, immutable
science and usage comparisons, no-extra-attempt recovery and independent
review. Native process interruption does not establish actual
power-interruption behavior.

The managed architecture PR starts from the reviewed main baseline and
reuses the native namespace and retained-content safeguards from draft
PR #291. PR #291 remains the separate checkpoint at `1701d6e`.
Its failed Standard shard exposed a changed retained-length diagnostic and a
test that injected a failure on a redundant second open. The architecture
branch restores the diagnostic and injects at the single open. Review the draft
checkpoint's hosted status and disposition separately before any integration.
