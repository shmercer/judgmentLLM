# Run the same saved public R workflow for each synthetic Batch provider.
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L)
package <- args[[1L]]
phase <- args[[2L]]
provider <- args[[3L]]
library(package, character.only = TRUE)
console <- normalizePath(Sys.getenv("MANAGED_R_CONSOLE"), mustWork = TRUE)
stopifnot(identical(normalizePath(getNamespaceInfo(asNamespace(package), "path")),
                    normalizePath(file.path(Sys.getenv("MANAGED_R_LIBRARY"), package))))
options(rubricllm.backend = console, pairwisellm.backend = console)

direct <- package == "rubricLLM"
limited <- file.exists("explicit-capacity")
retry_case <- file.exists("native-batch-retry")
study_scale <- file.exists("study-scale")
benchmark <- file.exists("benchmark-requests")
members <- if (benchmark) {
  scan("benchmark-requests", integer(), quiet = TRUE)
} else if (study_scale) 10001L else 3L
jobs_expected <- if (benchmark) scan("benchmark-jobs", integer(), quiet = TRUE) else if (retry_case) 1L else 3L
capture <- if (benchmark) readLines("benchmark-capture", warn = FALSE) else "full"
job_limit <- if (retry_case) 3L else if (!study_scale) 1L
capacity <- if (limited) list(basis = "total", amount = 2L)
initial_jobs <- if (limited) 2L else jobs_expected
store <- "batch-store"
route <- switch(provider,
  openai = c("responses", "gpt-6-luna", "openai.responses.text.format"),
  anthropic = c("messages", "claude-haiku-5-5", "anthropic.messages.output_config.format"),
  gemini = c("models.generate_content", "gemini-3.5-flash-lite",
             "gemini.generate_content.response_json_schema"))
ids <- sprintf(if (study_scale) "%05d" else "%03d", seq_len(members))
samples <- rep(c("Add a bench by the gate.", "Plant a maple for shade.", "Leave room to walk."),
               length.out = members)
labels <- if (provider == "gemini") c("top", "001") else rep("middle", 2L)

create_run <- function() {
  if (direct) {
    rubric <- rubric_spec("park", "Support a change to the park.", list(
      rubric_trait("01", "Clarity", "Identify a change.", stats::setNames(c(0, 4), c("low", labels[1L]))),
      rubric_trait("02", "Support", "Assess the reason.", stats::setNames(c(0, 7), c("low", labels[2L])))))
    spec <- scoring_spec(provider, route[[1L]], route[[2L]],
      rubric_responses(data.frame(ID = ids, text = samples)), rubric,
      capture = capture, generation = generation_spec(max_output_tokens = 500L),
      execution = execution_spec("batch_native", grouping = "grouped",
                                 explanations = FALSE, cache_policy = "off"),
      prompt = prompt_spec(structured_output = "native", native_mechanism = route[[3L]]))
    run <- prepare_scoring_batch(spec, store, max_job_requests = job_limit, batch_capacity = capacity,
                                 automatic_retry = retry_case)
    return(list(reference = store, seal = run$batch$manifest_sha256))
  }
  criteria <- data.frame(trait_id = "02", name = "Support", description = "Prefer a specific reason.")
  if (study_scale) {
    base_pair <- data.frame(ID1 = "anchor", ID2 = ids)
    pairs <- make_pairwise_batch_schedule(base_pair, criteria, include_reversals = FALSE)
    ids <- c("anchor", ids)
    samples <- c("Repair the walking path.", samples)
  } else {
    base_pair <- data.frame(ID1 = ids[1L], ID2 = ids[2L])
    pairs <- make_pairwise_batch_schedule(base_pair, criteria, repetitions = 2L, include_reversals = TRUE)
    pairs <- pairs[seq_len(3L), , drop = FALSE]
  }
  spec <- pairwise_spec(provider, route[[1L]], route[[2L]],
    write_pairwise_responses(data.frame(item_id = ids, text = samples), "essays.jsonl"), criteria,
    write_pairwise_pairs(pairs, "pairs.jsonl"), capture = capture, allow_ties = FALSE,
    execution = pairwise_execution("batch_native", grouping = "independent",
                                   explanations = FALSE, cache_policy = "off"),
    generation = pairwise_generation(max_output_tokens = 500L),
    prompt = pairwise_prompt(structured_output = "native", native_mechanism = route[[3L]]))
  run <- prepare_pairwise_batch(spec, pairs, "park", store, max_job_requests = job_limit,
                                batch_capacity = capacity, progress = FALSE, automatic_retry = retry_case)
  list(reference = run$reference, pairs = pairs, seal = run$reference$source_manifest_sha256)
}

check_status <- function(saved, accepted, missing = NULL) {
  status <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
  jobs <- status$data$original_progress
  if (!is.null(missing)) stopifnot(status$data$batch$missing_members == missing)
  stopifnot(identical(status$data$source_manifest_sha256, saved$seal),
            status$data$batch$jobs == jobs_expected, status$data$batch$accepted_jobs == accepted,
            status$data$batch$unresolved_operations == 0L,
            jobs$prepared == jobs_expected, jobs$accepted == accepted, jobs$uncertain == 0L,
            jobs$unsubmitted == jobs_expected - accepted,
            jobs$observed_processing + jobs$observed_terminal + jobs$accepted_without_status == accepted)
  if (status$data$batch$missing_members == 0L) {
    stopifnot(jobs$observed_terminal == accepted, !status$data$batch$accepted_collection_pending)
  }
  if (limited && accepted == initial_jobs) {
    stopifnot(jobs$previously_capacity_deferred == 3L - accepted,
              status$data$processing_capacity$basis == "total",
              status$data$processing_capacity$unit == "physical_requests",
              status$data$processing_capacity$known_remaining >= 0L)
  }
  invisible(status)
}

collect <- function(saved, advance = FALSE, final = FALSE, seconds = NULL) {
  wait <- if (!is.null(seconds)) seconds else if (final && study_scale) 1800 else if (final || advance) 7 else 2
  if (direct) {
    result <- collect_scoring_batch(saved$reference, advance_waves = advance, progress = FALSE,
                                    save_reference = final, wait_seconds = wait,
                                    poll_interval_seconds = 0.5)
    return(attr(result, "bundle_id"))
  }
  result <- collect_pairwise_batch(saved$reference, advance_waves = advance, progress = FALSE,
                                   wait_seconds = wait, poll_interval_seconds = 0.5)
  result$result_cut
}

if (retry_case) {
  retry <- function(saved, ids = NULL, ...) {
    if (direct) retry_scoring_batch(saved$reference, item_ids = ids, progress = FALSE, ...)
    else retry_pairwise_batch(saved$reference, pair_uids = ids, progress = FALSE, ...)
  }
  group_ids <- function(group) unlist(if (direct) group$item_ids else group$pair_uids)
  settle_retry_case <- function(saved, jobs) {
    for (i in seq_len(4L)) {
      cut <- collect(saved, final = TRUE, seconds = 20)
      status <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
      if (!status$data$batch$recovery_required && status$data$batch$accepted_jobs == jobs) {
        stopifnot(!is.null(cut))
        return(cut)
      }
    }
    stop("The synthetic Batch did not settle within the controlled collection passes.")
  }
  if (phase == "prepare") {
    saved <- create_run()
    saveRDS(saved, "saved-run.rds")
    check_status(saved, 0L, members)
  } else {
    saved <- readRDS("saved-run.rds")
    if (phase == "original") {
      if (direct) submit_scoring_batch(saved$reference)
      else submit_pairwise_batch(saved$reference, progress = FALSE)
      cut <- settle_retry_case(saved, 1L)
      saveRDS(cut, "original-cut.rds")
    } else if (phase == "automatic-start") {
      operation <- NULL
      for (i in seq_len(3L)) {
        collect(saved, advance = TRUE, seconds = 8)
        operation <- retry(saved, action = "outcome")$data$retry_operation
        if (!is.null(operation)) break
      }
      stopifnot(operation$origin == "automatic", operation$disposition == "pending",
                operation$accepted_requests == 2L)
      saveRDS(operation$operation_id, "automatic-operation.rds")
    } else if (phase %in% c("automatic-resume", "automatic-outcome")) {
      action <- if (phase == "automatic-resume") "resume" else "outcome"
      operation <- retry(saved, action = action)$data$retry_operation
      stopifnot(identical(operation$operation_id, readRDS("automatic-operation.rds")),
                operation$origin == "automatic", operation$disposition == "settled",
                operation$verified_member_receipts == 2L, operation$uncertain_requests == 0L)
    } else if (phase == "inspect") {
      first <- retry(saved, inspect = TRUE, page_size = 1L)
      stopifnot(first$automatic_retry, first$total$physical_requests == 3L,
                first$total$scientific_units == 3L,
                first$eligible_explicit$physical_requests == 2L,
                first$eligible_automatic$physical_requests ==
                  switch(provider, openai = 2L, anthropic = 1L, gemini = 0L),
                length(first$groups) == 1L)
      page <- first
      selected <- list()
      for (i in seq_len(first$total$physical_requests)) {
        eligible <- if (provider == "gemini") rep(TRUE, length(page$groups)) else
          vapply(page$requests, function(row) {
            row$reason %in% c("verified_expiration", "verified_server_error")
          }, logical(1L))
        selected <- c(selected, lapply(page$groups[eligible], group_ids))
        if (is.null(page$next_cursor)) break
        page <- retry(saved, inspect = TRUE, page_size = 1L, cursor = page$next_cursor)
        stopifnot(length(page$groups) == 1L)
      }
      stopifnot(length(selected) == 2L, is.null(page$next_cursor))
      saveRDS(selected, "selectors.rds")
    } else if (phase == "retry") {
      selections <- readRDS("selectors.rds")
      retry(saved, selections[[1L]])
      settle_retry_case(saved, 2L)
      retry(saved, selections[[2L]], action = "new")
      cumulative <- settle_retry_case(saved, 3L)
      saveRDS(cumulative, "cumulative-cut.rds")
    } else if (phase == "reopen") {
      selections <- readRDS("selectors.rds")
      first <- retry(saved, selections[[1L]])$data$retry_operation
      second <- retry(saved, action = "outcome")$data$retry_operation
      stopifnot(first$disposition == "settled", second$disposition == "settled",
                first$operation_id != second$operation_id,
                first$settled_requests == 1L, second$settled_requests == 1L)
      cumulative <- readRDS("cumulative-cut.rds")
      original <- readRDS("original-cut.rds")
      if (direct) {
        before <- scoring_batch_provenance(saved$reference, bundle_id = original)
        after <- scoring_batch_provenance(saved$reference, bundle_id = cumulative,
                                          include_retries = TRUE)
        usage <- scoring_batch_usage(saved$reference, include_retries = TRUE)
        original_coverage <- scoring_batch_coverage(saved$reference, bundle_id = original)
        cumulative_coverage <- scoring_batch_coverage(saved$reference, include_retries = TRUE)
        stopifnot(sum(before$results$status == "complete") == 2L,
                  sum(after$results$status == "complete") == 6L,
                  identical(cumulative_coverage$cut$bundle_id, cumulative),
                  original_coverage$overall$planned_scores == 6L,
                  original_coverage$overall$admitted_scores == 2L,
                  cumulative_coverage$overall$planned_scores == 6L,
                  cumulative_coverage$overall$admitted_scores == 6L,
                  identical(original_coverage$assessments$task_id, cumulative_coverage$assessments$task_id),
                  identical(original_coverage$assessments$primary_score[original_coverage$assessments$score_admitted],
                            cumulative_coverage$assessments$primary_score[original_coverage$assessments$score_admitted]))
      } else {
        before <- import_pairwise_batch_results(
          saved$pairs, reference = saved$reference, result_cut = original)
        after <- import_pairwise_batch_results(
          saved$pairs, reference = saved$reference, result_cut = cumulative)
        usage <- pairwise_request_usage(after)
        stopifnot(sum(before$scientific$status == "accepted") == 1L,
                  all(after$scientific$status == "accepted"),
                  identical(after$scientific$pair_uid, saved$pairs$pair_uid))
      }
      stopifnot(nrow(usage) == 5L, !anyDuplicated(usage$attempt_id))
    } else stop("Unknown installed native Batch retry phase.")
  }
  cat("Verified installed native Batch retry", package, provider, phase, "\n")
  quit(save = "no")
}

if (phase == "prepare") {
  saved <- create_run()
  saveRDS(saved, "saved-run.rds")
  check_status(saved, 0L, members)
} else {
  saved <- readRDS("saved-run.rds")
  if (phase == "submit-uncertain") {
    failed <- tryCatch(if (direct) submit_scoring_batch(saved$reference, progress = FALSE)
      else submit_pairwise_batch(saved$reference, progress = FALSE), error = identity)
    status <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
    stopifnot(inherits(failed, "error"), !status$data$batch$local_stop,
              status$data$batch$accepted_jobs == 0L, status$data$batch$unresolved_operations == 1L)
  } else if (phase == "stop-local") {
    result <- if (direct) stop_scoring(saved$reference) else stop_pairwise_batch(saved$reference)
    stopifnot(isTRUE(result$data$batch$local_stop))
  } else if (phase %in% c("cancel-originals", "cancel-unavailable")) {
    cancel <- function() {
      if (direct) cancel_scoring(saved$reference, progress = FALSE)
      else cancel_pairwise_batch(saved$reference, progress = FALSE)
    }
    if (phase == "cancel-unavailable") {
      fault <- tryCatch(cancel(), error = identity)
      stopifnot(inherits(fault, "error"))
      status <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
      stopifnot(!status$data$batch$local_stop)
    } else {
      result <- cancel()
      cancel_status <- result$data$batch$managed_cancellation
      pass <- result$data$cancel_pass
      stopifnot(isTRUE(result$data$batch$local_stop),
                cancel_status$acknowledged == if (provider == "anthropic") 2L else 3L,
                cancel_status$unresolved == 0L,
                identical(pass$schema_version, 1L), !pass$additional_eligible,
                pass$unknown == 0L, pass$unattempted == 0L)
    }
  } else if (phase == "collect-stopped") {
    status <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
    jobs <- status$data$batch$accepted_jobs
    stopifnot(status$data$batch$local_stop)
    # A short collection pass can publish a cut before every terminal job
    # has downloaded, especially when the other provider fixtures are busy.
    passes <- if (jobs == 0L) 1L else 3L
    for (i in seq_len(passes)) {
      cut <- collect(saved, advance = TRUE, seconds = if (jobs == 0L) 2 else 18)
      latest <- if (direct) scoring_status(saved$reference) else pairwise_batch_status(saved$reference)
      stopifnot(latest$data$batch$accepted_jobs == jobs)
      if (jobs == 0L || (latest$data$batch$missing_members == 0L &&
          !latest$data$batch$accepted_collection_pending)) break
    }
    stopifnot(!is.null(cut), jobs == 0L || latest$data$batch$missing_members == 0L)
    held <- status$data$batch$unresolved_operations > 0L
    stopifnot(held == file.exists("lost-first-create"))
    if (held) {
      resumed <- if (direct) resume_scoring_batch(saved$reference, progress = FALSE) else
        resume_pairwise_batch(saved$reference, progress = FALSE)
      resume_cut <- if (direct) attr(resumed, "bundle_id") else resumed$result_cut
      stopifnot(identical(resumed$status, "partial"), !is.null(resume_cut),
                resumed$data$batch$unresolved_operations == 1L)
    }
    saveRDS(list(cut = cut, jobs = jobs, held = held), "stopped-cut.rds")
  } else if (phase == "reopen-stopped") {
    report <- readRDS("stopped-cut.rds")
    successful <- if (report$jobs == 0L) 0L else if (provider == "anthropic") 1L else members
    if (direct) {
      coverage <- scoring_batch_coverage(saved$reference, report$cut)
      usage <- coverage$usage
      stopifnot(coverage$overall$planned_scores == 2L * members,
                coverage$overall$admitted_scores == 2L * successful)
      if (isTRUE(report$held)) {
        uncertain <- coverage$attempts$outcome == "acceptance_unresolved"
        index <- match(coverage$attempts$attempt_id[uncertain], usage$attempt_id)
        stopifnot(sum(uncertain) == 1L, coverage$request_counts$physical_requests == members,
                  !anyNA(index), is.na(usage$input_tokens[index]))
      }
    } else {
      imported <- import_pairwise_batch_results(saved$pairs, reference = saved$reference,
                                               result_cut = report$cut, research_dir = "stopped-archive")
      replay <- replay_pairwise_batch_results("stopped-archive", imported$research_export$manifest_sha256)
      usage <- pairwise_request_usage(replay)
      stopifnot(identical(replay$scientific, imported$scientific),
                nrow(replay$scientific) == members,
                sum(replay$scientific$status == "accepted") == successful)
      if (isTRUE(report$held)) {
        inspection <- inspect_pairwise_batch(saved$pairs, saved$reference,
                                             result_cut = report$cut, quiet = TRUE)
        stopifnot(nrow(inspection$comparisons) == members,
                  inspection$counts$uncertain_acceptance == 1L)
        held_attempt <- inspection$attempts$attempt_id[inspection$attempts$outcome == "uncertain_acceptance"]
        index <- match(held_attempt, usage$attempt_id)
        stopifnot(!anyNA(index), is.na(usage$input_tokens[index]))
      }
    }
    stopifnot(!anyDuplicated(usage$attempt_id))
  } else if (phase == "submit") {
    check_status(saved, 0L, members)
    if (direct) submit_scoring_batch(saved$reference)
    else submit_pairwise_batch(saved$reference, progress = FALSE)
    check_status(saved, initial_jobs, members)
  } else if (phase == "pending") {
    collect(saved)
    check_status(saved, initial_jobs, members)
  } else if (phase == "capacity-freed") {
    collect(saved, seconds = 15)
    check_status(saved, 2L, 2L)
  } else if (phase == "advance") {
    collect(saved, advance = TRUE)
    check_status(saved, 3L, 2L)
  } else if (phase == "third-finished") {
    stopifnot(study_scale)
    collect(saved, seconds = 90)
    check_status(saved, 3L, members - 1L)
  } else if (phase == "interrupt-collection") {
    stopifnot(study_scale)
    tryCatch(collect(saved, seconds = 120), error = function(e) message(conditionMessage(e)))
    stopifnot(file.exists("interrupted-collection"))
    check_status(saved, 3L, members - 1L)
  } else if (phase == "collect") {
    started <- proc.time()[["elapsed"]]
    cut <- collect(saved, final = TRUE)
    elapsed <- proc.time()[["elapsed"]] - started
    if (study_scale) {
      status <- check_status(saved, jobs_expected)
      missing <- status$data$batch$missing_members
      message(sprintf("Saved study-scale cut has %d of %d physical members.",
                      members - missing, members))
      if (benchmark) {
        cat(sprintf("%.6f,%d\n", elapsed, members - missing),
            file = "benchmark-collection.csv", append = TRUE)
      }
      if (!is.null(cut)) saveRDS(cut, "saved-cut.rds")
      if (missing == 0L) {
        stopifnot(!is.null(cut))
        file.create("study-scale-completed")
      }
    } else {
      stopifnot(!is.null(cut))
      saveRDS(cut, "saved-cut.rds")
      check_status(saved, 3L, 0L)
    }
  } else if (phase == "reopen") {
    check_status(saved, jobs_expected, 0L)
    cut <- readRDS("saved-cut.rds")
    if (direct) {
      report <- scoring_batch_coverage(saved$reference, cut)
      results <- report$results
      usage <- report$usage
      stopifnot(report$overall$planned_scores == 2L * members, report$overall$admitted_scores == 2L * members,
                nrow(results) == 2L * members,
                setequal(paste(results$item_id, results$trait_id),
                         as.vector(outer(ids, c("01", "02"), paste))),
                all(results$category_label == labels[match(results$trait_id, c("01", "02"))]))
    } else {
      report <- import_pairwise_batch_results(saved$pairs, reference = saved$reference, result_cut = cut)
      results <- report$scientific
      usage <- pairwise_request_usage(report)
      stopifnot(identical(results$pair_uid, saved$pairs$pair_uid), all(results$status == "accepted"),
                identical(results$winner_id, vapply(saved$pairs$presented_order, `[[`, "", 1L)))
    }
    input_tokens <- if (provider == "openai") 20L else 7L
    output_tokens <- if (provider == "openai") 10L else 3L
    stopifnot(nrow(usage) == members, !anyDuplicated(usage$attempt_id),
              setequal(usage$attempt_id, results$attempt_id),
              all(usage$input_tokens == input_tokens), all(usage$output_tokens == output_tokens))
  } else stop("Unknown installed Batch scheduling phase.")
}
cat("Verified installed Batch scheduling", package, provider, phase, "\n")
