# Credential-free acceptance of the installed public R interfaces.
# Run each phase in a separate R session from the same private working directory.
phase <- commandArgs(TRUE)
stopifnot(length(phase) == 1L)
if (phase == "install") {
  installed <- rubricLLM::install_backend(bundle = Sys.getenv("PACKAGE_H_BUNDLE"))
  stopifnot(installed$status %in% c("reused", "installed"))
} else {
  direct <- rubricLLM::check_setup(quiet = FALSE, details = TRUE)
  compare <- pairwiseLLM::check_setup(quiet = FALSE, details = TRUE)
  stopifnot(direct$build$status == "verified", compare$build$status == "verified",
            identical(direct$backend$executable, compare$backend$executable))
  if (phase == "prepare") {
    direct_tutorial <- new.env()
    sys.source(system.file("examples", "researcher-scoring.R", package = "rubricLLM"),
               envir = direct_tutorial)
    spec <- direct_tutorial$spec
    prepared <- rubricLLM::prepare_scoring_live(spec, "rubric-pilot")
    again <- rubricLLM::prepare_scoring_live(spec, "rubric-pilot")
    stopifnot(identical(again$run_id, prepared$run_id))
    changed <- spec
    changed$model <- "different-model"
    stopifnot(inherits(try(rubricLLM::prepare_scoring_live(changed, "rubric-pilot"),
                           silent = TRUE), "try-error"))
    preview <- rubricLLM::preview_scoring_live(prepared, "010")
    stopifnot(preview$availability == "exact", length(preview$requests) == 1L)
    pairwise_tutorial <- new.env()
    sys.source(system.file("examples", "researcher-comparison.R", package = "pairwiseLLM"),
               envir = pairwise_tutorial)
    choice <- pairwiseLLM::prepare_pairwise_decisions_run(pairwise_tutorial$choice)
    preview <- pairwiseLLM::preview_pairwise(pairwise_tutorial$choice,
      choice$pairs$backend_pair_uid[[1L]], prepared = TRUE)
    stopifnot(length(preview$data$requests) == 1L, nrow(choice$pairs) == 6L)
    writeLines(choice$saved_reference, "choice-location.txt")
  } else if (phase == "reopen") {
    choice <- readLines("choice-location.txt")
    scoring <- rubricLLM::list_scoring_runs(path = getwd())
    comparisons <- pairwiseLLM::list_pairwise_runs()
    stopifnot(nrow(scoring) >= 1L, nrow(comparisons) >= 1L)
    saved <- rubricLLM::read_scoring_run("rubric-pilot")
    stopifnot(rubricLLM::scoring_status(saved)$data$results == 0L)
    prepared <- pairwiseLLM::pairwise_decisions_status(choice)
    stopifnot(prepared$data$results == 0L)
    first <- pairwiseLLM::publish_pairwise_decisions_result_cut(reference = choice)
    again <- pairwiseLLM::import_pairwise_decisions_result_cut(choice)
    stopifnot(identical(first$scientific, again$scientific),
              identical(pairwiseLLM::pairwise_request_usage(first),
                        pairwiseLLM::pairwise_request_usage(again)))
  } else stop("Use install, prepare, or reopen.")
}
