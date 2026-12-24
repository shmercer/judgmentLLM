# Qualifying selected-member Gemini Batch retries

Gemini Developer and Vertex AI have independent live qualification gates.
New ordinary managed Developer runs can use the saved-run retry contract.
Authentic selected-member replay remains unverified. This campaign collects
authentic evidence for one backend, model,
regional route where applicable, terminal-state class, and failure code at a
time. It uses synthetic text only.

## Provider evidence

| Evidence | Gemini Developer | Vertex AI |
| --- | --- | --- |
| Original job | Named Batch Operation, exact original uploaded File, authoritative terminal state, and named result File | Named regional BatchPredictionJob, exact sealed BigQuery input, authoritative job state, and the named BigQuery output |
| Member identity | Original JSONL key in a row from the named File | Independent scalar `member_key` carried from the input table to the bound output snapshot. Confirm that identical request bodies with different keys stay distinct and that the key is outside the model's request body. |
| Success and usage | One keyed generation response with any reported `usageMetadata` | Named output table schema and keyed response/status cells plus any `usageMetadata` inside the successful response |
| Candidate failure | One keyed terminal `google.rpc.Status` containing integer code 13 or 14 and no generation response | One keyed terminal structured Status that the observed output schema unambiguously distinguishes from a string status and a successful response |

Developer documents keyed File results and structured member errors. Vertex
documents the BigQuery request and output contracts and has an independent
terminal-state enum. Record the actual File row or BigQuery field type from the
qualification run, including what the provider returns for an error. In
particular, a BigQuery STRING column that resembles JSON does not establish
structured error semantics. Record reported model and prompt, candidate,
thinking, cached-input and total counters when present. Preserve missing usage
as missing. [Developer Batch](https://ai.google.dev/gemini-api/docs/batch-api) ·
[Developer Batch REST](https://ai.google.dev/api/batch-api) ·
[Developer usage](https://ai.google.dev/api/generate-content#UsageMetadata) ·
[Vertex BigQuery Batch](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference/new-job-from-bigquery) ·
[Vertex job states](https://docs.cloud.google.com/vertex-ai/docs/reference/rest/v1/JobState) ·
[Vertex usage](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1beta1/GenerateContentResponse)

Codes INTERNAL (13) and UNAVAILABLE (14) are candidates for separate
qualification. A generic API retry recommendation cannot establish that a
terminal Batch member can be submitted again independently. Require original
acceptance, the successful terminal job class currently admitted by
JudgmentLLM, a completely verified source, exact once-only membership, no
successful generation for the selected member, and no conflicting evidence.
Exclude active internal retries, top-level job or HTTP errors, uncertain
creates, missing rows, partial job outcomes, malformed rows, cancellations,
expiration, safety refusals, permanent failures, DEADLINE_EXCEEDED,
RESOURCE_EXHAUSTED, UNKNOWN, and error prose.

For Developer, record Google documentation or written guidance that supports a
new Batch for the selected terminal failure under the same authority. For
Vertex, obtain Google confirmation that a separately authorized Batch job
may submit the selected, verified terminal member again on this route. The
documented Vertex resume operation processes an incomplete job under its own
contract and does not establish selected-subset replay. Google handles retries
within active Batch execution. [Vertex resume](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference/resume-job) ·
[Vertex retry strategy](https://docs.cloud.google.cn/gemini/platform/models/retry-strategy?hl=en)

## Campaign and cost

Use one fresh campaign directory per backend. Each contains two original jobs,
one with two independent direct rubric scores and one with two presentation
orders of a forced-choice comparative judgment. Use at most one selected
one-member replay after a separate review and explicit authorization. No code
forces or chases failures. Do not repeat the originals solely to provoke a
transient error, exhaust quota, or manipulate service health. If all four
members succeed or none fails in a qualifying way, record an inconclusive
result. Next seek a provider-supplied acceptance fixture backed by authentic
terminal evidence, a provider-approved test surface, or a future
independently approved small window to capture a naturally occurring failure.

The script caps requested generation at 512 output tokens per request.
For cost planning, using 8,192 input and 1,024 billable output tokens per
request, including thinking, five requests cost about USD 0.013 for Developer
`gemini-3.5-flash-lite` at USD 0.15/1.25 per million input/output tokens, and
USD 0.010 for regional Vertex `gemini-3.1-flash-lite` at USD 0.1375/0.825.
These are model-charge estimates. Recost using the applicable account and
region before approval. Vertex BigQuery storage and operations are separate.
For this experiment, budget for one input table, output table, and read-only
snapshot per job for the approved retention period. Check dataset storage,
copy/read pricing and any existing compute commitments with the administrator.
[Developer prices](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite) ·
[Vertex Batch prices](https://cloud.google.com/model-garden/pricing) ·
[BigQuery prices](https://cloud.google.com/bigquery/pricing)

Developer needs a designated project's original configured Gemini API key.
Vertex needs an existing billing-enabled project and same-region BigQuery
dataset, supported model and Vertex endpoint, required Vertex and BigQuery
permissions, and ADC for an attached or impersonated service account. Set the
project ID, number, location and dataset as described in the Vertex guide.
Do not put secrets into the report or campaign files. Set retention long
enough for review and first collect within the dataset's time-travel window.
[Vertex setup and retention](vertex.md#bigquery-resources-for-vertex-native-batch)

## Executable preparation and review

From an environment with JudgmentLLM installed, run these offline commands
with new private directory paths. Vertex planning uses its nonsecret route
settings and does not discover credentials.

```bash
python scripts/gemini_batch_retry_qualification.py plan developer ./developer-campaign
python scripts/gemini_batch_retry_qualification.py plan vertex ./vertex-campaign
```

Record the two plan digests and review the fixed request count, chosen model,
resource scope, expected cost, and retention. Once the maintainer explicitly
authorizes a specific plan and operations, use `submit-original` for the
chosen directory and study and pass the approved digest with
`--authorized-plan-sha256`. Use `collect-original` with the same digest for
poll and collection. Repeat it as needed in a new process. It cannot dispatch
an original or retry. Use `inspect ROOT STUDY` to write and verify the original
audit, and rerun with `--bundle-id` to check the same cut. An ambiguous create
must remain unresolved until authoritative original evidence is available.

When `inspect` exposes a candidate, run the following offline command with
the selected original UID. It writes one private review packet for the
backend. The packet links the original acceptance and source evidence and
commits the unchanged scientific request under a different provider row key.

```bash
python scripts/gemini_batch_retry_qualification.py prepare-replay CAMPAIGN STUDY \
  --bundle-id ORIGINAL_BUNDLE --request-uid ORIGINAL_REQUEST_UID
```

The packet grants no provider access and makes no retry executable in
production. Have a reviewer verify the authentic terminal evidence, account,
request digest, distinct provider key, and existing provider documentation
before separately approving a provider-supervised one-member test. That test
must use the original authenticated authority and execution scope. Stop if the
provider cannot establish that relationship or guarantee the candidate is
terminal. Retain the original job and the new job separately. The packet is
evidence for a prospective registry entry. It does not replace the installed
JudgmentLLM acceptance tests after a narrow promotion.

## Proposed registry and acceptance

Use a versioned, checked-in registry of reviewed records, initially empty.
An exact lookup should bind backend, API version, wire contract, model, Vertex
location and credential mode when relevant, output type and structured error
origin, terminal job class, and individual RPC code. Include the provider
documentation revision, evidence report digest, reviewer and review date,
disposition, and any expiry or provider restriction. At dispatch, check that
every selected member matches a valid record and the currently verified
original run, credential and cloud resources. Keep authorization and lineage
with the original run. Never use a project/account change, alias, synthetic
record, unreviewed model, or another backend to satisfy the gate. Promotion
and revocation belong to code review and have no runtime override.

For a single record to qualify, preserve the accepted original and complete
named result cut, a successful control, the qualified failure, unchanged
scientific payload, distinct accepted replay Job and key, and verified
responses and usage before and after. For Vertex preserve the actual typed
BigQuery schema and the original immutable snapshot. If Google only supplies
support for its managed resume flow, leave the selected-member capability
closed. If evidence supports only one code, model, route, or backend, qualify
only that exact scope.

After narrow promotion, independently test the installed public retry path
under a separately approved evidence plan. A selected member retains
`request_uid` and task IDs, gains a new attempt ID and new accepted Batch
job, and does not resend controls. Interrupt after durable recording and
again at an authorized recovery boundary using the offline fixture. Replay
the same explicit command, show one accepted create and one new member
receipt, and verify wrong-account rejection and collect-only zero sends.
Reopen the original and cumulative named cuts. Reconcile every requested,
accepted, failed, successful, withheld, and unresolved member by identity
and count reported usage once per observation. Preserve missing counters.
Use the installed 5,001 and 25,001 offline cases for scale. Do not use paid
workloads to establish scale.

## Evidence report template

Complete one copy for each backend and candidate code. Use private evidence
paths and hashes for anything containing a resource identifier or response.

- Decision, exact scope and reviewer, including documented replay authority
  for Vertex and a link to the provider statement.
- Candidate package version, exact commit, transport and API version, model,
  route, plan digest, approved time and charge ceiling, and proof of original
  credential continuity without credentials or tokens.
- Original accepted job receipt and named cut, terminal state and timestamp,
  exact source identity or snapshot generation, row inventory, and verified
  complete membership and usage.
- Successful control and failing member references, provider field path and
  type, code, exact member and request binding, and absence of successful
  response, disputed evidence, and prior retry.
- Replay approval, unchanged request digest, original and new job IDs and
  attempt IDs, selected UID and task IDs, new key, and accepted result receipt.
- Original and cumulative audit digests and counts, fresh-process recovery,
  unchanged control, repeated explicit command and collect-only send counts,
  and aggregate reported usage including missing fields.
- Actual model and cloud charges or billing evidence, retention dates, and
  open questions. Record an inconclusive result when evidence is absent.
