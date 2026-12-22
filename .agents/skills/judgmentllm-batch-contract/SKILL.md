---
name: judgmentllm-batch-contract
description: Review or change JudgmentLLM native Batch adapters, durable submission and recovery, keyed result collection, or Batch-specific CLI and export contracts. Use for native Batch work, including OpenAI, Gemini Developer, Anthropic, and Vertex where the route is in scope.
---

# JudgmentLLM native Batch contracts

Read the [native Batch contract](../../../docs/native-batch.md), its
[contract-first acceptance matrix](../../../docs/native-batch.md#contract-first-acceptance),
and [Milestone 5](../../../docs/implementation-plan.md#milestone-5---native-batches-managed-bulk-live-and-caching).
Use the [validation skill](../judgmentllm-validate/SKILL.md) for Standard verification and the applicable R,
native platform and resource checks. Reuse the shared Batch core, public entry
points and synthetic fixtures. Keep provider wire details in the adapter.

## Establish the route contract

Identify the exact provider, endpoint, SDK/wire scope, request and output
framing, job/source binding, and available reconciliation and cancellation
proof. Check parameter parity and omission, mode/cache/tier admission, and
failure before auth or transport for unsupported combinations. Use only
capabilities established for that route. Mark unverified operations as pending
provider-document or synthetic protocol evidence.

- **OpenAI** — Use the documented
  [generative Batch scopes](../../../docs/native-batch.md#openai-generative-batch-m5-pr3).
  Keep Chat and Responses distinct. Check the original job/input, authorized
  output/error file roles and exact bytes through observed EOF.
- **Gemini Developer** — Start from the
  [offline preparation and SDK probes](../../../docs/native-batch.md#gemini-developer-batch-offline-preparation-m5-pr5).
  For the Developer generative route, verify keyed JSONL, File/Operation binding
  and lost upload/create acknowledgment recovery against the reviewed contract.
  Keep Decisions out of this native Batch route. Preparation and a synthetic SDK
  probe establish only their tested offline boundaries.
- **Anthropic** — [Messages Batch V14](../../../docs/native-batch.md#anthropic-messages-batch-m5-pr4)
  supports ordinary public submission and eligible continuation for the
  admitted managed cache-off rubric and comparative study scopes. Exercise
  the documented scheduler, partition and lifecycle boundaries in offline
  fixtures. Use the [study case sheet](../../../docs/study-handoff/live-case-sheets.md#anthropic-intended-size-acceptance-and-recovery)
  for the separately authorized actual provider pilot. Recover from a
  retained acceptance receipt. If create acknowledgment is lost without one,
  listing cannot exactly correlate the job, so keep the submission unresolved
  and do not repeat the POST. Verify keyed results and stream settlement.
  [R acceptance](../../../docs/r-interoperability.md#m5-pr4-anthropic-batch-acceptance)
- **Vertex** — Scope planned work to the separately reviewed Vertex Gemini route.
  Establish project, location, storage input/output and IAM boundaries against
  the provider contract. GCS and BigQuery are integration choices to verify.
  Prove accepted-job and output identity within that scope, independently of the
  Gemini Developer File/Operation contract. [Vertex guide](../../../docs/vertex.md), [design decisions](../../../docs/decisions.md)

## Prove the lifecycle and privacy offline

- **Submission and recovery.** Persist immutable intent before forwarding and an
  authorized receipt before projecting acceptance or usage. Prove one forward
  per operation instance with an independent synthetic service ledger. Exercise
  lost acknowledgment, receipt-before-projection interruption and fresh-process
  resume. Recover from the original receipt or reconcile the same operation.
  Leave unknown acceptance unresolved. A successor requires the documented
  explicit invocation, exact authoritative nonacceptance and a fenced old
  sender. Keep scientific attempts distinct from control operations. Exercise
  sticky stop and late discovery when cancellation behavior changes.
- **Keyed results and usage.** Bind sources to the accepted job and rows to
  immutable request keys. Exercise reordered, partial, error-only, duplicate
  and conflicting results, missing members, and source exhaustion against
  documented bounds. Resume the same job and cursor in a fresh process.
  Preserve accepted work, immutable IDs and prior exports. Count usage once per
  physical member across replay and task fan-out. Keep unavailable counts,
  probabilities and costs null.
- **Capture and diagnostics.** Exercise full and minimal capture. Screen provider
  data, keys and source identities before durable hashing or writing. Check the
  contract's safe-original, allowed-derivative and withheld dispositions, with
  fixed safe diagnostics for unsafe data. Verify permitted full-capture bytes and
  minimal-mode retention. Scan receipts, JSONL/CSV, logs, diagnostics, SQLite
  including WAL, staging and temporary files for synthetic credential/raw
  markers and prohibited hashes. Verify that rejected data cannot advance a
  cursor, settle a result or acquire an identity.
- **Installed CLI and R.** Use the existing
  [installed Batch lifecycle gate](../../../docs/r-interoperability.md#m5-pr2-native-batch)
  and its R/jsonlite consumer for affected Batch contracts. Exercise separate
  installed CLI processes outside the checkout for prepare, submit, status,
  partial collect, resume/recovery and export. Check exit status, the JSON
  stdout envelope and safe stderr diagnostics. Have R read actual generated
  canonical JSONL, R CSV and audit companions. Verify leading-zero IDs,
  original/presented orientation, attempts, outcomes, complete mappings and
  probabilities where available, missing values, provenance and replay usage.
  Run the native process and resource checks for the affected boundaries.

Use deterministic offline transports and fixtures. This skill grants no
authority for credentials, real provider calls, billing, capability promotion
or publication. Live qualification requires separate explicit authorization
under the route's reviewed plan.
