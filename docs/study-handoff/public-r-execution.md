# Public R execution for Package G

Use the installed research packages and their reviewed JudgmentLLM backend. Configure the ordinary provider credential in R before starting work. An explicit public R scoring, submit, start or eligible continuation call expresses execution intent on a supported route. Saved seals identify the original local preparation. Use the same original directory, input files and provider credential on continuation. [Public execution contract](../public-execution.md) · [Credential setup](package-g-vm-credentials.md)

Preparation, local status, preview and reading verified results run offline. Batch collection and remote refresh explicitly contact the provider. Continuing a partially executed run can send unused original work. Use local status first when the outcome of a previous call is uncertain.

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

For a one-call launch, use `rubricLLM::score_responses(rubric_spec, rubric_dir, recovery_safe = TRUE)` or `pairwiseLLM::run_pairwise_live(pair_spec, run_id, pair_store, pair_reference)` with new run locations. In a fresh session, pass the original rubric directory to `read_scoring_live_results()`, or pass the original comparison reference and original pairs to `read_pairwise_live_run()`. Read scientific outcomes and physical usage from the verified result. For comparisons, `pairwise_request_usage()` exposes physical usage and `pairwise_coverage()` checks the scheduled occurrences.

The first admitted send of a saved original V3 run binds the configured credential privately. Eligible continuation requires the same key. The SDK uses the key verified by that check. A pre-change run with prior admissions and missing credential evidence remains available for local inspection and result reopening. Those historical receipts are insufficient to establish which credential can send the remaining work.

## Native Batch

In the installed managed study setup use `prepare_scoring_batch()` followed by `submit_scoring_batch()`, or `prepare_pairwise_batch()` followed by `submit_pairwise_batch()`. Keep the returned run or original reference and schedule. After an accepted job, use the matching `collect_*_batch()` or eligible `resume_*_batch()` on that original work. Local `scoring_status()` and `pairwise_batch_status()` inspect the saved run. Keep the native provider job identity and usage when importing the results.

For the current cache-off managed candidate, the public operations reach the ordinary OpenAI Responses and Anthropic Messages controllers and the original Gemini Developer controller. The Gemini Developer seal is carried by the public R package as preparation identity. Earlier provider-specific approval records still apply to their own historical routes. Explicit cache cases currently use a separate qualification controller. Cache-off ordinary R submission and Gemini Developer selected-member retry retain their existing gates. [Exact Batch case sheets](live-case-sheets.md) · [Cache qualification authority](cache-qualification-authority.md)

## Decisions

For native rubric Decisions, use `score_responses()` with the supported V4 provider, mode and question grouping on the managed build. Keep the saved run directory for eligible `resume_scoring()`. For provider-backed fixed Choice, use `write_pairwise_decisions_schedule()`, set its bound presentations in the V4 spec, write it with `write_pairwise_spec()`, then use `prepare_pairwise_decisions_run()` and explicitly invoke `start_pairwise_decisions_run()` with the saved reference. Use the route-appropriate original continuation path. The `run_pairwise_decisions()` shortcut is for the synthetic Decisions exercise.

OpenAI has bound grouped live Choice. Gemini Developer and TypeSafe Jev have bound grouped live Choice and bound single-question live or managed bulk-live Choice. The bound path does not admit OpenAI independent Choice or grouped managed bulk-live Choice. Use the published Decisions cut or route-specific scientific reader where the installed runtime supports it. Preserve native probabilities and confidence evidence and the correct original essay mapping. [Decisions modes and recovery](../decisions-study-execution.md)

## Qualification records

The [preparation script](prepare-generative-witnesses.R) stages the fixed
synthetic cases offline. The [witness script](run-generative-witness.R) uses
the installed public R functions to start or reopen one saved case. Run
`reopen` in a fresh R session with provider credentials unset. Use
`checkpoint` only for the separately scheduled single-concurrency recovery
case. It settles one request before exiting. Start the original case in a new
session to continue its untouched work.


The 36-cell generative matrix and three targeted recoveries use the public R functions above. The six Pop!_OS ordinary live cases are the first actual provider tests of the private native capability candidate. Their public R evidence counts toward the matrix if independently accepted. Record once-only physical usage, scientific admission and fresh-session reopening. [Generative case sheets](package-g-generative-cases.md)
