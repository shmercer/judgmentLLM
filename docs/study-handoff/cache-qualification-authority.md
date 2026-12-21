# Separately authorized native Batch cache qualification

Package F retains ordinary and study production gates on revision 3. The
existing OpenAI study approval requires cache-off scope, Anthropic study
approval excludes revision 3, and the independently scoped legacy live
qualification runners build different payloads. A maintainer approval record
alone cannot make this candidate send an exact cache-enabled Batch. See
`execution/_openai_batch_admission.py`, `native_batch.py`, and the two
managed ordinary Batch controllers.

Before a live evaluation, independently review a qualification-only controller
for the approved exact model, method, route and case sheet. Bind the request to
the approved source and installed payload, an existing managed preparation
seal and ordered member/row commitments, exact scope of the provider account,
absolute operation and spend bounds, expiry, and approved credential source.
Resolve the credential only after validating the approved local case and
scope. Use a dedicated synthetic qualification run and authoritative managed
receipt flow. The authorization must be per case, single-use for new creates,
and able to reconcile the same operation after interruption without authorizing
replacement sends. Verify the original durable receipt, poll and collect
from original accepted jobs, and export sanitized observed usage and result
evidence. Review failure cases for mismatched artifacts, scope, seals, counters
and budget, unavailable acceptance, concurrent reuse, and safe same-job
recovery. Confirm unapproved production and retry commands still refuse. This
proposal grants no new execution authority.

## Estimate cost from observed usage

Read the verified original or cumulative publication through the public R
reader and export one usage CSV with one row per physical attempt. Preserve
the provider, endpoint, model, semantics version, input/output, cache reads,
aggregate writes and observed write classes. Keep original and cumulative
exports separate for cost calculation. Use the technical
`scripts/estimate_batch_cache_cost.py` with the independently reviewed
exact case rates. It makes no provider requests and emits estimates with
price date, source and scope. Join by `run_id` and `attempt_id`; leave
provider-reported charges in their own columns.

For the candidate OpenAI 30-minute policy, uncached input is input minus
observed writes and reads. A negative residual invalidates the estimate.
Messages input is the already uncached count; use observed read tokens and
5-minute and 1-hour subdivisions once each. Positive aggregate writes with
an incomplete split have unavailable exact cost. An observed zero aggregate
write lends zero write cost. Missing usage never becomes a zero estimate.
The operator must verify prices, pricing-class eligibility and allowed
retention for the exact case before using this procedure. The result is an
attempt-level estimate before external account adjustments.
