# Execute from a fresh private directory with both candidate R packages installed.
# No provider is contacted. The native Choice runs are prepared and published locally.
phase <- commandArgs(TRUE)
stopifnot(length(phase) == 1L)
direct <- new.env()
compare <- new.env()
sys.source(system.file("examples", "researcher-scoring.R", package = "rubricLLM"), direct)
sys.source(system.file("examples", "researcher-comparison.R", package = "pairwiseLLM"), compare)

if (phase %in% c("matching", "conflict")) {
  spec <- direct$spec
  if (phase == "conflict") spec$model <- "gpt-6.1-terra"
  result <- tryCatch(rubricLLM::prepare_scoring_live(spec, "concurrent-direct"), error = identity)
  if (phase == "matching") stopifnot(inherits(result, "rubricllm_run"))
  else stopifnot(inherits(result, "error"), grepl("occupied", conditionMessage(result)))
  if (phase == "matching") writeLines(result$run_id, tempfile("direct-identity-", tmpdir = getwd()))
} else if (phase == "recover") {
  lost_reply <- function(...) stop("Simulated loss after durable preparation")
  lost <- try(testthat::with_mocked_bindings(
    rubricLLM::prepare_scoring_live(direct$spec, "lost-r-return"),
    save_original_scoring_seal = lost_reply, .package = "rubricLLM"), silent = TRUE)
  stopifnot(inherits(lost, "try-error"))
  verified <- rubricLLM::prepare_scoring_live(direct$spec, "lost-r-return")
  stopifnot(verified$outcome == "prepared", !is.null(verified$original_live$source_manifest_sha256),
            rubricLLM::scoring_status(verified)$data$results == 0L)

  previous <- rubricLLM:::scoring_lifecycle_call
  stop_before_prepare <- function(command, ...) {
    if (identical(command, c("runs", "prepare"))) stop("Simulated failure before backend prepare")
    previous(command, ...)
  }
  stopifnot(inherits(try(testthat::with_mocked_bindings(
    rubricLLM::prepare_scoring_live(direct$spec, "unsealed-local-intent"),
    scoring_lifecycle_call = stop_before_prepare, .package = "rubricLLM"), silent = TRUE), "try-error"))
  stopifnot(inherits(try(rubricLLM::prepare_scoring_live(direct$spec, "unsealed-local-intent"),
                        silent = TRUE), "try-error"))

  input <- pairwiseLLM::write_pairwise_responses(compare$responses, "responses.jsonl")
  pairs <- pairwiseLLM::write_pairwise_pairs(compare$schedule, "pairs.jsonl")
  spec <- pairwiseLLM::pairwise_spec("anthropic", "messages", "claude-haiku-5-5",
    input, compare$criteria, pairs = pairs, capture = "full",
    prompt = pairwiseLLM::pairwise_prompt(structured_output = "native"),
    generation = pairwiseLLM::pairwise_generation(max_output_tokens = 2048L),
    execution = pairwiseLLM::pairwise_execution("live"))
  prepared <- pairwiseLLM::prepare_pairwise_live(spec, reference = "pilot.live.json")
  repeated <- pairwiseLLM::prepare_pairwise_live(spec, reference = "pilot.live.json")
  stopifnot(identical(prepared$run_id, repeated$run_id), isTRUE(repeated$reused))

  first <- pairwiseLLM::prepare_pairwise_decisions_run(compare$choice, store = "choice-a")
  second <- pairwiseLLM::prepare_pairwise_decisions_run(compare$choice, store = "choice-b")
  a <- pairwiseLLM::publish_pairwise_decisions_result_cut(reference = first$saved_reference)
  b <- pairwiseLLM::publish_pairwise_decisions_result_cut(reference = second$saved_reference)
  stopifnot(!identical(a$result_reference, b$result_reference))
  stopifnot(file.rename(a$result_reference, paste0(a$result_reference, ".fixture-backup")))
  stopifnot(file.copy(b$result_reference, a$result_reference))
  different <- tryCatch(pairwiseLLM::import_pairwise_decisions_result_cut(first$saved_reference),
                        error = identity)
  stopifnot(inherits(different, "error"), grepl("original run and destination", conditionMessage(different)))
  stopifnot(file.remove(a$result_reference))
  recovered <- pairwiseLLM::import_pairwise_decisions_result_cut(first$saved_reference)
  stopifnot(identical(recovered$provenance$handoff_sha256, a$provenance$handoff_sha256),
            identical(recovered$scientific, a$scientific), identical(
              pairwiseLLM::pairwise_request_usage(recovered), pairwiseLLM::pairwise_request_usage(a)
            ))
} else stop("Use matching, conflict, or recover.")
