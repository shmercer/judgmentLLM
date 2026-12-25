# Run with the installed package and managed console provisioned by run.py.
args <- commandArgs(TRUE)
stopifnot(length(args) == 4L)
package <- args[[1L]]
phase <- args[[2L]]
provider <- args[[3L]]
mode <- args[[4L]]
library(package, character.only = TRUE)
console <- normalizePath(Sys.getenv("MANAGED_R_CONSOLE"), mustWork = TRUE)
stopifnot(identical(normalizePath(getNamespaceInfo(asNamespace(package), "path")),
                    normalizePath(file.path(Sys.getenv("MANAGED_R_LIBRARY"), package))))
options(rubricllm.backend = console, pairwisellm.backend = console)

direct <- package == "rubricLLM"
current <- Sys.getenv("MANAGED_R_REQUIRE_CURRENT") == "true"
count <- if (mode == "live") 1L else 3L
concurrency <- if (mode == "live") 1L else 2L
route <- switch(provider,
  openai = c("responses", "gpt-6-luna", "openai.responses.text.format"),
  anthropic = c("messages", "claude-haiku-5-5", "anthropic.messages.output_config.format"),
  gemini = c("models.generate_content", "gemini-3.5-flash-lite",
             "gemini.generate_content.response_json_schema"))
ids <- c("001", "002", "003")
responses <- data.frame(item_id = ids, text = c(
  "Add a bench by the gate.", "Plant a maple to shade the path.", "Make room for a wheelchair."))
criteria <- data.frame(trait_id = "02", name = "Support", description = "Prefer a specific reason.")
pairs <- data.frame(pair_id = "park", pair_uid = sprintf("p%02d", seq_len(count)),
  left_item_id = "001", right_item_id = "002", trait_id = "02",
  source_pair_uid = c(NA_character_, "p01", "p01")[seq_len(count)],
  repetition_index = c(0L, 0L, 1L)[seq_len(count)],
  is_reversal = c(FALSE, TRUE, FALSE)[seq_len(count)], reversal_group = "park-orientation")
pairs$presented_order <- list(c("001", "002"), c("002", "001"), c("001", "002"))[seq_len(count)]

configuration <- function() {
  if (direct) {
    con <- file("essays.jsonl", "w", encoding = "UTF-8")
    jsonlite::stream_out(responses[seq_len(count), ], con, verbose = FALSE)
    close(con)
    rubric <- rubric_spec("park", "Support a change to the park.", list(
      rubric_trait("01", "Clarity", "Identify a change.", c(low = 0, middle = 4)),
      rubric_trait("02", "Support", "Assess the reason.", c(low = 0, middle = 7))))
    scoring_spec(provider, route[[1L]], route[[2L]], list(path = "essays.jsonl", format = "jsonl"),
      rubric, capture = "full", generation = generation_spec(max_output_tokens = 500L),
      execution = execution_spec(mode, grouping = "grouped", explanations = FALSE,
        cache_policy = "off", concurrency = concurrency),
      prompt = prompt_spec(structured_output = "native", native_mechanism = route[[3L]]))
  } else {
    input <- write_pairwise_responses(responses, "essays.jsonl")
    schedule <- write_pairwise_pairs(pairs, "pairs.jsonl")
    pairwise_spec(provider, route[[1L]], route[[2L]], input, criteria, pairs = schedule,
      capture = "full", allow_ties = FALSE,
      execution = pairwise_execution(mode, explanations = FALSE, cache_policy = "off",
                                     concurrency = concurrency),
      generation = pairwise_generation(max_output_tokens = 500L),
      prompt = pairwise_prompt(structured_output = "native", native_mechanism = route[[3L]]))
  }
}

is_launch <- file.exists("one-call")
run <- if (is_launch) "launched" else "prepared"
reference <- paste0(run, ".json")
status <- function() {
  if (direct) scoring_status(run) else pairwise_live_status(reference)
}
advance <- function(limit = NULL) {
  if (direct) resume_scoring(run, max_new_requests = limit, progress = TRUE)
  else resume_pairwise_live_run(reference, max_new_requests = limit, progress = TRUE)
}
seal <- function(state) state$data$generative_run$source_manifest_sha256
check_results <- function(completed) {
  if (direct) {
    opened <- read_scoring_live_results(run)
    results <- opened$results
    stopifnot(nrow(results) == completed * 2L, all(results$status == "complete"),
              all(results$category_label == "middle"),
              identical(results$trait_id, rep(c("01", "02"), completed)),
              identical(sort(results$item_id), rep(ids[seq_len(completed)], each = 2L)))
    if (current || !is.null(opened$coverage)) {
      stopifnot(nrow(opened$assessments) == 2L * count,
                identical(opened$assessments$item_id, rep(ids[seq_len(count)], each = 2L)),
                identical(opened$assessments$trait_id, rep(c("01", "02"), count)),
                opened$coverage$overall$planned == 2L * count,
                opened$coverage$overall$admitted == 2L * completed,
                opened$coverage$overall$missing == 2L * (count - completed))
    }
    usage <- scoring_usage(opened)
  } else {
    opened <- read_pairwise_live_run(reference, pairs)
    results <- subset(opened$scientific, status == "accepted")
    stopifnot(identical(results$pair_uid, pairs$pair_uid[seq_len(completed)]),
              identical(results$winner_id, c("001", "002", "002")[seq_len(completed)]))
    report <- pairwise_coverage(pairs, opened)
    usage <- pairwise_request_usage(opened)
    summary <- pairwise_request_usage_summary(usage)
    input <- subset(summary$tokens, counter == "input_tokens")
    stopifnot(sum(report$comparisons$planned) == count,
              sum(report$comparisons$admitted) == completed,
              identical(report$gaps$pair_uid, pairs$pair_uid[seq_len(count) > completed]),
              summary$n_attempts == count, input$n_attempts_reporting == completed)
  }
  stopifnot(nrow(usage) == count, !anyDuplicated(usage$attempt_id),
            sum(is.na(usage$input_tokens)) == count - completed,
            sum(usage$input_tokens, na.rm = TRUE) == completed * 20L,
            sum(usage$output_tokens, na.rm = TRUE) == completed * 10L)
}

if (phase == "prepare") {
  spec <- configuration()
  valid <- if (direct) validate_scoring(spec)$data$valid else validate_pairwise(spec)$valid
  stopifnot(isTRUE(valid))
  if (direct) {
    saved <- prepare_scoring_live(spec, "prepared")
    bad <- saved
    bad$original_live$source_manifest_sha256 <- strrep("0", 64L)
    fault <- tryCatch(read_scoring_live_results(bad), error = identity)
    stopifnot(inherits(fault, "rubricllm_run_storage_error"))
  } else {
    stopifnot(dir.create("prepared"))
    prepare_pairwise_live(spec, "park", "prepared", "prepared.json")
    stopifnot(file.copy("prepared.json", "wrong-reference.json"))
    fault <- tryCatch(pairwise_live_status("wrong-reference.json"), error = identity)
    stopifnot(inherits(fault, "error"))
  }
  digests <- vapply(seq_len(count), function(i) {
    preview <- if (direct) preview_scoring_live("prepared", ids[[i]])
    else preview_pairwise_live("prepared.json", pairs$pair_uid[[i]])
    stopifnot(identical(preview$availability, "exact"), length(preview$requests) == 1L)
    entry <- preview$requests[[1L]]
    if (direct) stopifnot(identical(vapply(entry$tasks, `[[`, "", "trait_id"), c("01", "02")))
    entry$payload$sha256
  }, character(1L))
  writeLines(digests, "expected-wire.txt")
  saveRDS(spec, "configuration.rds")
  before <- if (direct) scoring_status("prepared") else pairwise_live_status("prepared.json")
  stopifnot(before$data$untouched_original_requests == count, before$data$results == 0L)
  saveRDS(seal(before), "prepared-seal.rds")
  if (provider == "openai" && is_launch) {
    unsupported <- spec
    if (direct && current) {
      explained <- spec
      explained$execution$explanations <- TRUE
      explained_run <- prepare_scoring_live(explained, "explained")
      explained_wire <- preview_scoring_live(explained_run, ids[[1L]])$requests[[1L]]
      stopifnot(grepl('"explanation"', explained_wire$payload_text, fixed = TRUE))
      unsupported$generation <- generation_spec(max_output_tokens = 128001L)
    } else {
      unsupported$execution$explanations <- TRUE
    }
    fault <- tryCatch({
      if (direct) prepare_scoring_live(unsupported, "unsupported")
      else {
        stopifnot(dir.create("unsupported"))
        prepare_pairwise_live(unsupported, "unsupported", "unsupported", "unsupported.json")
      }
    }, error = identity)
    stopifnot(inherits(fault, "error"))
    if (direct && current) {
      stopifnot(inherits(fault, "rubricllm_backend_command_error"),
                identical(fault$category, "unsupported_capability"),
                identical(fault$retryable, FALSE))
    } else {
      stopifnot(grepl("native output|native schema", conditionMessage(fault), ignore.case = TRUE))
    }
  }
} else if (phase == "launch") {
  spec <- readRDS("configuration.rds")
  if (direct) {
    if (current) score_responses(spec, run, progress = TRUE)
    else score_responses(spec, run, recovery_safe = TRUE, progress = TRUE)
  } else {
    stopifnot(dir.create(run))
    run_pairwise_live(spec, "park", run, reference, progress = TRUE)
  }
  stopifnot(status()$run_status == "completed")
} else if (phase == "checkpoint") {
  resumed <- advance(2L)
  expected_rows <- if (direct) 4L else 2L
  stopifnot(resumed$data$untouched_original_requests == 1L,
            resumed$data$results == expected_rows,
            resumed$data$peak_physical_concurrency == 2L)
} else if (phase == "resume") {
  stopifnot(status()$data$untouched_original_requests == 1L || mode == "live")
  resumed <- advance()
  stopifnot(resumed$run_status == "completed", resumed$data$attempts == count)
} else if (phase == "interrupt") {
  fault <- tryCatch(advance(), error = identity)
  stopifnot(inherits(fault, "error"))
} else if (phase == "hold") {
  invisible(tryCatch(advance(), error = identity))
  stopifnot(status()$data$unresolved_submissions == 1L)
  invisible(tryCatch(advance(), error = identity))
  stopifnot(status()$data$unresolved_submissions == 1L, status()$data$attempts == 1L)
} else if (phase == "stop") {
  stopped <- if (direct) stop_scoring("prepared") else stop_pairwise_live_run("prepared.json")
  stopifnot(stopped$run_status == "cancelled")
} else if (phase == "zero") {
  check_results(0L)
} else if (phase == "partial") {
  check_results(2L)
} else if (phase == "wrong-key") {
  fault <- tryCatch(advance(), error = identity)
  stopifnot(inherits(fault, "error"),
            grepl("original provider credential", conditionMessage(fault), fixed = TRUE),
            status()$data$untouched_original_requests == 1L)
} else if (phase == "reopen") {
  stopifnot(status()$run_status == "completed", status()$data$retry_operations == 0L)
  check_results(count)
  if (direct) {
    export_scoring_results(run, "portable")
    stopifnot(nrow(read_rubric_results("portable/results.jsonl")$results) == 2L * count)
    jsonlite::write_json(scoring_usage(read_scoring_live_results(run)),
                         "portable/physical-usage.json", na = "null", auto_unbox = TRUE)
  }
} else stop("Unknown installed generative phase.")
if (!is_launch && phase != "prepare") {
  stopifnot(identical(seal(status()), readRDS("prepared-seal.rds")))
}
cat("Verified installed generative", package, provider, phase, "\n")
