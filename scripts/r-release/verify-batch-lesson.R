# Public Batch calls and the installed lesson, using the offline fixture launcher.
args <- commandArgs(TRUE)
case <- args[[1L]]
phase <- args[[2L]]
backend <- Sys.getenv("MANAGED_R_CONSOLE")
options(rubricllm.backend = backend, pairwisellm.backend = backend)
direct <- case != "comparative-terminal"
package <- if (direct) "rubricLLM" else "pairwiseLLM"
script <- if (direct) "researcher-scoring.R" else "researcher-comparison.R"
lesson <- new.env()
lesson$commandArgs <- function(...) "batch_native"
sys.source(system.file("examples", script, package = package), envir = lesson)
folder <- lesson$study_path
reference <- file.path(folder, "bridge-batch_native")
has_choice <- function(x) length(x) == 1L && !is.na(x) && nzchar(x)
selected <- function() if (direct) lesson$read_scoring_index() else lesson$read_comparison_index()

if (phase == "prepare") {
  dir.create(folder, mode = "0700")
  if (direct) {
    spec <- lesson$spec
    if (case == "terminal") {
      spec <- rubricLLM::scoring_spec(
        "gemini", "models.generate_content", "gemini-3.5-flash-lite",
        lesson$input, lesson$rubric, capture = "full",
        generation = rubricLLM::generation_spec(max_output_tokens = 500L),
        execution = rubricLLM::execution_spec("batch_native", explanations = FALSE, cache_policy = "off"),
        prompt = rubricLLM::prompt_spec(structured_output = "native")
      )
    }
    run <- rubricLLM::prepare_scoring_batch(spec, reference,
      max_job_requests = if (case == "terminal") 1L else 3L,
      batch_capacity = if (case == "terminal") list(basis = "total", amount = 12000L))
    lesson$remember_scoring_run("bridge", "batch_native", run$run_id, reference)
  } else {
    pairs <- lesson$schedule[1:2, ]
    spec <- pairwiseLLM::pairwise_spec(
      "gemini", "models.generate_content", "gemini-3.5-flash-lite",
      pairwiseLLM::write_pairwise_responses(lesson$responses, "responses.jsonl"),
      lesson$criteria, pairs = pairwiseLLM::write_pairwise_pairs(pairs, "pairs.jsonl"),
      capture = "full", generation = pairwiseLLM::pairwise_generation(max_output_tokens = 500L),
      execution = pairwiseLLM::pairwise_execution("batch_native", cache_policy = "off"),
      prompt = pairwiseLLM::pairwise_prompt(structured_output = "native")
    )
    run <- pairwiseLLM::prepare_pairwise_batch(spec, pairs, store = reference,
      max_job_requests = 1L, batch_capacity = list(basis = "total", amount = 12000L))
    lesson$remember_comparison_run("bridge", "batch_native", run$reference$run_id, reference)
  }
} else if (phase == "submit") {
  if (direct && case == "uncertain") {
    invisible(tryCatch(rubricLLM::submit_scoring_batch(reference), error = identity))
    status <- rubricLLM::scoring_status(reference)
    stopifnot(status$data$batch$accepted_jobs == 0L, status$data$batch$unresolved_operations == 1L)
    rubricLLM::stop_scoring(reference)
  } else if (direct) {
    rubricLLM::submit_scoring_batch(reference)
  } else pairwiseLLM::submit_pairwise_batch(reference)
} else if (phase == "collect" && case %in% c("terminal", "comparative-terminal")) {
  # This backend reports the synthetic terminal Job as a collection error.
  # Verify the observed state locally before selecting a named cut in fresh R.
  failed <- tryCatch(
    if (direct) rubricLLM::collect_scoring_batch(reference, wait_seconds = 4)
    else pairwiseLLM::collect_pairwise_batch(reference, wait_seconds = 4),
    error = identity
  )
  status <- if (direct) rubricLLM::scoring_status(reference) else pairwiseLLM::pairwise_batch_status(reference)
  states <- vapply(status$data$original_jobs, `[[`, "", "state")
  stopifnot(inherits(failed, "error"), identical(states, c("failed", "pending")))
} else if (phase == "select-terminal") {
  entry <- selected()
  stopifnot(identical(entry$reference, reference), !has_choice(entry$cut_id))
  status <- if (direct) rubricLLM::scoring_status(entry$reference) else
    pairwiseLLM::pairwise_batch_status(entry$reference)
  status_run <- if (direct) status$run_id else status$reference$run_id
  stopifnot(identical(status_run, entry$run_id),
            identical(vapply(status$data$original_jobs, `[[`, "", "state"), c("failed", "pending")))
  if (direct) {
    cut <- rubricLLM::publish_scoring_batch_result_cut(entry$reference)
    stopifnot(has_choice(cut$bundle_id), identical(cut$run_id, entry$run_id),
              identical(cut$cut_kind, "original"))
    lesson$remember_scoring_run(entry$prompt_id, entry$mode, entry$run_id, entry$reference,
                                cut$bundle_id, cut_kind = cut$cut_kind)
  } else {
    unchanged <- tryCatch(pairwiseLLM::import_pairwise_batch_results(reference = entry$reference),
                          error = identity)
    stopifnot(inherits(unchanged, "error"),
              grepl("before selecting a verified result cut", conditionMessage(unchanged), fixed = TRUE))
    cut <- pairwiseLLM::import_pairwise_batch_results(
      reference = entry$reference, publish_current = TRUE)$result_cut
    stopifnot(has_choice(cut$bundle_id), identical(cut$run_id, entry$run_id),
              identical(cut$scope, "original"))
    lesson$remember_comparison_run(entry$prompt_id, entry$mode, entry$run_id,
                                   entry$reference, cut$bundle_id)
  }
} else if (phase %in% c("collect", "retry")) {
  entry <- selected()
  if (phase == "retry") {
    stopifnot(case == "combined", identical(entry$cut_kind, "original"))
    before <- lesson$open_scoring_cut(entry)
    failed <- before$assessments$item_id[before$assessments$outcome %in% "terminal_failure"]
    stopifnot(length(failed) == 1L, sum(before$assessments$score_admitted) == 1L)
    rubricLLM::retry_scoring_batch(reference, item_ids = failed)
  }
  if (direct) {
    collected <- rubricLLM::collect_scoring_batch(reference, wait_seconds = 7,
      poll_interval_seconds = 0.5, save_reference = TRUE, advance_waves = FALSE)
    id <- attr(collected, "bundle_id")
    kind <- attr(collected, "cut_kind")
    stopifnot(has_choice(id), identical(kind, if (phase == "retry") "combined" else "original"))
    if (phase == "retry") {
      stopifnot(identical(selected(), entry), id != entry$cut_id)
      utils::write.csv(entry[names(entry) != "cut_kind"], "legacy-original-index.csv", row.names = FALSE)
    }
    lesson$remember_scoring_run(entry$prompt_id, entry$mode, entry$run_id,
                                entry$reference, id, cut_kind = kind)
  } else {
    collected <- pairwiseLLM::collect_pairwise_batch(reference, wait_seconds = 4,
      poll_interval_seconds = 0.5, advance_waves = FALSE)
    id <- collected$result_cut$bundle_id
    stopifnot(has_choice(id), identical(collected$result_cut$scope, "original"))
    lesson$remember_comparison_run(entry$prompt_id, entry$mode, entry$run_id, entry$reference, id)
  }
} else if (phase == "reopen") {
  entry <- selected()
  if (direct) {
    scores <- lesson$open_scoring_cut(entry)
    coverage <- lesson$export_scoring_cut(scores, entry)
    if (case == "combined") {
      stopifnot(identical(entry$cut_kind, "combined"), identical(scores$cut$cut_kind, "combined"),
                all(coverage$status == "admitted"))
      lesson$index_path <- "legacy-original-index.csv"
      previous <- selected()
      stopifnot(identical(previous$cut_kind, "original"), previous$cut_id != entry$cut_id)
      original <- lesson$open_scoring_cut(previous)
      stopifnot(identical(original$cut$cut_kind, "original"))
      previous_coverage <- lesson$export_scoring_cut(original, previous)
      stopifnot(setequal(previous_coverage$status, c("admitted", "unsuccessful")))
    } else {
      stopifnot(!nrow(scores$results), all(is.na(scores$assessments$primary_score)))
      if (case == "terminal") {
        stopifnot(setequal(coverage$outcome, c("terminal_job_failure", "not_submitted")),
                  setequal(coverage$status, c("unsuccessful", "not_submitted")))
      } else stopifnot(all(coverage$status == "unresolved"),
                      all(coverage$outcome == "acceptance_unresolved"))
    }
    path <- file.path(folder, paste0("bridge-batch_native-", entry$cut_id, "-coverage.csv"))
    stored <- utils::read.csv(path, colClasses = "character")
    stopifnot(identical(stored$status, coverage$status), identical(stored$outcome, coverage$outcome),
              all(stored$cut_kind == entry$cut_kind), all(stored$cut_id == entry$cut_id))
  } else {
    cut <- lesson$open_comparison_cut(entry)
    stopifnot(nrow(cut$model) == 0L, identical(cut$result_cut$scope, "original"))
    lesson$export_comparison_cut(cut, entry)
    path <- file.path(folder, paste0("bridge-batch_native-reason-", entry$cut_id, "-coverage.csv"))
    stored <- utils::read.csv(path, colClasses = "character")
    stopifnot(all(stored$status == "missing"),
              setequal(stored$execution_outcome, c("pending", "terminal_job_failure")))
  }
} else stop("Unsupported Batch lesson fixture phase.")
cat("PASS", case, phase, "\n")
