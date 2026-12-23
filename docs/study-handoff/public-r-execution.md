# Public R execution for Package G

Use the installed research packages and their reviewed JudgmentLLM backend. Configure the ordinary provider credential in R before starting work. An explicit public R scoring, submit, start or eligible continuation call expresses execution intent on a supported route. Saved seals identify the original local preparation. Use the same original directory, input files and provider credential on continuation. [Public execution contract](../public-execution.md) · [Credential setup](package-g-vm-credentials.md)

Preparation, local status, preview and reading verified results run offline. Batch collection and remote refresh explicitly contact the provider. Continuing a partially executed run can send unused original work. Use local status first when the outcome of a previous call is uncertain.

## Disk space during preparation and recovery

For supported managed workflows, a plan, exact prepared preview or prepared
Batch reports additional retained and peak bytes and the available space on
the named local volume. A low-space forecast produces an informational
message. You can use the normal submission command when the needed writes
fit. Allow space for larger responses, concurrent runs, held readers and
publication or backup copies at their destinations.

If a storage write fails, keep the original run directory and the R reference.
Free space where the diagnostic points, then collect or resume the original
run. Check the reported remote job IDs and result-expiration information if
available. A live response or an unproved acknowledgment may need explicit
reconciliation. Recovering a saved run does not authorize another paid send.

## Generative live and managed bulk-live

Construct a V3 `scoring_spec()` or `pairwise_spec()` with an admitted model and route, `mode = "live"` or `"bulk_live"`, and the supported prompt and generation settings. The Package G witness uses `cache_policy = "off"`, full capture and the original local V3 store on the selected volume. Preserve the original store and reference. A researcher who chooses the saved workflow can prepare offline, inspect, then launch explicitly.

```r
# Direct rubric. rubric_spec is a rubricLLM::scoring_spec().
rubric_run <- rubricLLM::prepare_scoring_live(rubric_spec, rubric_dir)
rubricLLM::scoring_status(rubric_run)
rubricLLM::resume_scoring(rubric_run, progress = TRUE)

# Fixed comparison. pair_spec is a pairwiseLLM::pairwise_spec().
# pair_store is an existing private local directory.
pairwiseLLM::prepare_pairwise_live(pair_spec, run_id, pair_store, pair_reference)
pairwiseLLM::pairwise_live_status(pair_reference)
pairwiseLLM::resume_pairwise_live_run(pair_reference, progress = TRUE)
```

For a one-call launch on the compatible managed backend, use `rubricLLM::score_responses(rubric_spec, rubric_dir)` or `pairwiseLLM::run_pairwise_live(pair_spec, run_id, pair_store, pair_reference)` with new run locations. In a fresh session, pass the original rubric directory to `read_scoring_live_results()`, or pass the original comparison reference and original pairs to `read_pairwise_live_run()`. For rubric scoring, the verified cut includes the normalized outcomes, planned assessment coverage and physical usage. Use `on_chunk` to process verified rubric results in bounded groups. For comparisons, `pairwise_request_usage()` exposes physical usage and `pairwise_coverage()` checks the scheduled occurrences.

The first admitted send of a saved original V3 run binds the configured credential privately. Eligible continuation requires the same key. The SDK uses the key verified by that check. A pre-change run with prior admissions and missing credential evidence remains available for local inspection and result reopening. Those historical receipts are insufficient to establish which credential can send the remaining work.

## Native Batch

In the installed managed study setup use `prepare_scoring_batch()` followed by `submit_scoring_batch()`, or `prepare_pairwise_batch()` followed by `submit_pairwise_batch()`. Keep the returned run or original reference and schedule. After an accepted job, use the matching `collect_*_batch()` or eligible `resume_*_batch()` on that original work. Local `scoring_status()` and `pairwise_batch_status()` inspect the saved run. Keep the native provider job identity and usage when importing the results.

For the current cache-off managed candidate, the public operations reach the ordinary OpenAI Responses and Anthropic Messages controllers and the original Gemini Developer controller. The packages check the original preparation, and dispatch uses the normally configured provider key. Earlier provider-specific approval records apply to their historical routes. Explicit cache cases use a separate qualification controller. Gemini Developer selected-member retry has its own qualification gate. [Exact Batch case sheets](live-case-sheets.md) · [Cache qualification authority](cache-qualification-authority.md)

Use a private qualified local store for managed preparation. Your RStudio
project, source files and detached result copies can use separate locations.
Follow the public preparation diagnostic if the proposed store is unsuitable.

Saved status shows prepared and accepted originals, the retained observations
of provider processing and terminal status, and unsubmitted or uncertain
originals. Missing local results are counted separately. A configured
processing allowance can show verified reservations and remaining capacity
for the same credential in this managed store. Other stores, clients and
keys can use additional provider capacity.

After the original public submit call, use
`collect_scoring_batch(run, wait_seconds = 300, advance_waves = TRUE)` or
`collect_pairwise_batch(reference, wait_seconds = 300, advance_waves = TRUE)`
to advance eligible originals. After a managed Responses first-submit failure
before dispatch, or after a retained accepted upload with no create intent,
inspect local status, remedy the local problem and use the same timed call with
`advance_waves = TRUE`, the saved run and its original credential. Omit wave
advancement to collect only accepted work. A rate-limit response alone supplies no verified negative receipt for
an uncertain upload or create. Keep the saved run and its original credential,
collect independently accepted work, and reconcile any checked provider
receipt before submitting replacement work. Hold unresolved acceptance
for review if the provider evidence is insufficient.

### Managed Anthropic Messages Batch

Set `concurrency` when building an Anthropic Messages native Batch spec to
limit outstanding original jobs in that saved run. When omitted for a new
managed cache-off run, the controller admits eligible jobs within provider
capacity and the local invocation limits. Earlier saved runs retain their
sealed scheduling policy.
Each job defaults to at most 5,000 physical requests or 32 MiB of encoded
input, whichever comes first. A grouped rubric request counts once even
when it scores several traits. The ordinary managed backend accepts larger
targets of up to 25,000 requests and 128 MiB per job through the public
preparation functions. Anthropic enforces the provider account's shared
capacity. You can prepare and run the study without entering those quotas.
[Batch partitioning, scheduling and recovery](../native-batch.md#ordinary-anthropic-messages-original-waves)

```r
# Use these execution settings when constructing the two Anthropic specs.
rubric_exec <- rubricLLM::execution_spec(
  "batch_native", grouping = "grouped", explanations = FALSE,
  cache_policy = "off", concurrency = 2L
)
pair_exec <- pairwiseLLM::pairwise_execution(
  "batch_native", grouping = "independent", explanations = FALSE,
  cache_policy = "off", concurrency = 2L
)

# Set execution = rubric_exec in scoring_spec() and execution = pair_exec in pairwise_spec().
# Use the original fixed pair schedule as pairs.
# Use the default job sizes for the rubric run.
rubricLLM::prepare_scoring_batch(rubric_spec, rubric_dir)
# Optional larger job sizes for the independent fixed comparisons.
prepared <- pairwiseLLM::prepare_pairwise_batch(
  pair_spec, pairs, run_id, pair_store,
  max_job_requests = 25000L, max_job_input_bytes = 128L * 1024L^2
)
reference <- prepared$reference
```

Keep the original rubric directory and save the comparative `reference`
and `pairs`. Submit once with the configured `ANTHROPIC_API_KEY`. Use the
same key for remote collection, eligible continuation and retry. An
explicit collection call with `advance_waves = TRUE` can send queued jobs
and incur charges. It honors any saved concurrency limit, starts queued
jobs in sealed order and advances as verified capacity becomes available. Use a
bounded wait and check local status before continuing that same run.

```r
# Run once when ready to submit each workflow.
rubricLLM::submit_scoring_batch(rubric_dir)
pairwiseLLM::submit_pairwise_batch(reference, pairs = pairs)

# Continue the same saved runs until the originals have settled.
rubric_run <- rubricLLM::read_scoring_run(rubric_dir)
rubricLLM::scoring_status(rubric_run)
scoring <- rubricLLM::collect_scoring_batch(
  rubric_run, wait_seconds = 600, advance_waves = TRUE, save_reference = TRUE
)
pairwiseLLM::pairwise_batch_status(reference)
comparison <- pairwiseLLM::collect_pairwise_batch(
  reference, pairs = pairs, wait_seconds = 600, advance_waves = TRUE
)
if (identical(comparison$status, "ok") && !is.null(comparison$result_cut)) {
  saveRDS(list(reference = reference, pairs = pairs, result_cut = comparison$result_cut),
          "comparison-original.rds")
}
```

Collection without wave advancement reads accepted work. For managed
Anthropic Messages, advance queued originals with the timed collection
call shown above. Use local status to inspect an uncertain create and
retain its original store. An unverified create holds its slot. When
`attr(scoring, "result_reference")` is available, a fresh R session can
read `scoring_batch_coverage(rubric_dir)` after verified settlement, or provide
`bundle_id` to reopen a named cut. This verifies coverage, saved outcomes and
physical usage. Set `inspect_retries = TRUE` for current retry eligibility
and dispatch readiness, or request diagnostics through
`retry_scoring_batch(run, inspect = TRUE)`. Without inspection, those
diagnostics are unavailable.
For the comparative run, pass the three saved fields from
`comparison-original.rds` to `import_pairwise_batch_results()` in a fresh
session. Use `inspect_pairwise_batch()` separately for retry diagnostics.
Both result readers accept `progress = TRUE` for local progress in scripts.
A verified expiration
can be selected explicitly through `retry_scoring_batch()` or
`retry_pairwise_batch()`. Keep the original results and usage receipt when
reopening the cumulative result after retry.

### Reopen a one-job Gemini Developer Batch

Use native Gemini JSON Schema with `cache_policy = "off"` when preparing
the grouped rubric or fixed comparative spec. Submit once through the
public function with the configured `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
Keep the original store, the comparative reference and pairs, and the
credential used for submission. After an interruption, inspect local
status before continuing collection from the same run.

```r
# Collect from the accepted original jobs using the configured key.
rubricLLM::scoring_status(rubric_dir)
scoring <- rubricLLM::collect_scoring_batch(rubric_dir, wait_seconds = 600)
cut_id <- attr(scoring, "bundle_id")
if (identical(scoring$status, "ok") && !is.null(cut_id)) {
  saveRDS(cut_id, "gemini-rubric-cut.rds")
}

pairwiseLLM::pairwise_batch_status(reference)
comparison <- pairwiseLLM::collect_pairwise_batch(reference, pairs = pairs, wait_seconds = 600)
if (identical(comparison$status, "ok") && !is.null(comparison$result_cut)) {
  saveRDS(list(reference = reference, pairs = pairs, result_cut = comparison$result_cut),
          "gemini-comparison-original.rds")
}
```

In a fresh R session the named rubric cut and comparative result cut allow
local result and usage reopening without a provider credential.

```r
coverage <- rubricLLM::scoring_batch_coverage(
  rubric_dir, bundle_id = readRDS("gemini-rubric-cut.rds")
)
saved <- readRDS("gemini-comparison-original.rds")
results <- pairwiseLLM::import_pairwise_batch_results(
  saved$pairs, reference = saved$reference, result_cut = saved$result_cut
)
pairwiseLLM::pairwise_request_usage(results)
```

## Decisions

For native rubric Decisions, use `score_responses()` with the supported V4 provider, mode and question grouping on the managed build. Keep the saved run directory for eligible `resume_scoring()`. For provider-backed fixed Choice, use `write_pairwise_decisions_schedule()`, set its bound presentations in the V4 spec, write it with `write_pairwise_spec()`, then use `prepare_pairwise_decisions_run()` and explicitly invoke `start_pairwise_decisions_run()` with the saved reference. Use the route-appropriate original continuation path. The `run_pairwise_decisions()` shortcut is for the synthetic Decisions exercise.

OpenAI has bound grouped live Choice. Gemini Developer and TypeSafe Jev have bound grouped live Choice and bound single-question live or managed bulk-live Choice. The bound path does not admit OpenAI independent Choice or grouped managed bulk-live Choice. Use the published Decisions cut or route-specific scientific reader where the installed runtime supports it. Preserve native probabilities and confidence evidence and the correct original essay mapping. [Decisions modes and recovery](../decisions-study-execution.md)

For a settled managed fixed Choice run, publish its verified cut to a new
local directory outside the original store. Keep the saved result reference
and the original run and schedule. In a fresh R session, open the result
reference without a provider credential.

```r
# choice_reference is the original managed run reference.
output_dir <- normalizePath("path/to/existing/output-directory", mustWork = TRUE)
result_reference <- file.path(output_dir, "choice-original-result.json")
pairwiseLLM::publish_pairwise_decisions_result_cut(
  reference = choice_reference,
  destination = file.path(output_dir, "choice-original-export"),
  reference_out = result_reference
)
choice <- pairwiseLLM::import_pairwise_decisions_result_cut(result_reference)
choice$scientific
pairwiseLLM::pairwise_request_usage(choice)
```

In the Jev workflow, a reported confidence of zero remains a valid value.
Omitted or null confidence leaves a judgment out of scientific admission.
The question audit distinguishes the two cases.

## Qualification records

The [preparation script](prepare-generative-witnesses.R) stages the fixed
synthetic cases offline. The [witness script](run-generative-witness.R) uses
the installed public R functions to start or reopen one saved case. Run
`reopen` in a fresh R session with provider credentials unset. Use
`checkpoint` only for the separately scheduled single-concurrency recovery
case. It settles one request before exiting. Start the original case in a new
session to continue its untouched work.


The 36-cell generative matrix and three targeted recoveries use the public R functions above. The six Pop!_OS ordinary live cases are the first actual provider tests of the private native capability candidate. Their public R evidence counts toward the matrix if independently accepted. Record once-only physical usage, scientific admission and fresh-session reopening. [Generative case sheets](package-g-generative-cases.md)
