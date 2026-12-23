# Launch or reopen one prepared Package G generative case.
# Usage: Rscript run-generative-witness.R ACTION BACKEND CASE_DIR
# ACTION is start, checkpoint (targeted recovery only), or reopen.
# Set the normal provider key in the R environment before start/checkpoint.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("start", "checkpoint", "reopen"))
action <- args[[1L]]
backend <- normalizePath(args[[2L]], winslash = "/", mustWork = TRUE)
folder <- normalizePath(args[[3L]], winslash = "/", mustWork = TRUE)
witness <- jsonlite::read_json(file.path(folder, "local-case.json"))
preview <- jsonlite::read_json(file.path(folder, "approved-payload-candidate.json"))
requests <- lapply(preview, function(x) {
  stopifnot(identical(x$availability, "exact"), length(x$requests) == 1L)
  entry <- x$requests[[1L]]
  stopifnot(identical(entry$output_format, "native_json_schema"),
            identical(digest::digest(charToRaw(enc2utf8(entry$payload_text)),
                                     algo = "sha256", serialize = FALSE),
                      entry$payload$sha256))
  entry
})
stopifnot(length(requests) == witness$requests,
          identical(lapply(requests, `[[`, "payload"), witness$exact_payloads))
direct <- identical(witness$task, "direct")
if (direct) {
  store <- dirname(witness$reference)
  before <- rubricLLM::scoring_status(store, backend)
} else {
  before <- pairwiseLLM::pairwise_live_status(witness$reference, backend)
}
same_original <- function(status) {
  stopifnot(identical(status$data$generative_run$source_manifest_sha256,
                      witness$source_manifest_sha256),
            status$data$planned_requests == witness$requests)
}
same_original(before)
stopifnot(before$data$unresolved_submissions == 0L)
if (action != "reopen") {
  remaining <- before$data$untouched_original_requests
  if (action == "checkpoint") {
    stopifnot(isTRUE(witness$recovery), witness$concurrency == 1L,
              remaining == witness$requests)
  }
  if (!isTRUE(witness$recovery)) {
    stopifnot(remaining == witness$requests || before$run_status == "completed")
  }
  limit <- if (action == "checkpoint") 1L else max(1L, remaining)
  status <- if (direct) {
    rubricLLM::resume_scoring(store, backend, progress = TRUE, max_new_requests = limit)
  } else {
    pairwiseLLM::resume_pairwise_live_run(witness$reference, backend, progress = TRUE,
                                        max_new_requests = limit)
  }
  same_original(status)
  stopifnot(status$data$unresolved_submissions == 0L)
  if (action == "checkpoint") {
    stopifnot(status$data$untouched_original_requests == remaining - 1L,
              status$data$submission_certainty$accepted == 1L,
              status$data$peak_physical_concurrency == 1L)
  } else {
    stopifnot(status$run_status == "completed", status$data$attempts == witness$requests,
              status$data$untouched_original_requests == 0L)
    if (remaining > 0L && (isTRUE(witness$recovery) || witness$concurrency > 1L)) {
      stopifnot(length(status$data$peak_physical_concurrency) == 1L,
                status$data$peak_physical_concurrency >= 1L,
                status$data$peak_physical_concurrency <= witness$concurrency)
    }
  }
  fields <- c("attempts", "successful_results", "untouched_original_requests",
              "peak_physical_concurrency")
  print(status$data[intersect(fields, names(status$data))])
} else {
  stopifnot(before$run_status == "completed", before$data$attempts == witness$requests)
  if (direct) {
    results <- rubricLLM::read_scoring_live_results(store, backend)
    usage <- rubricLLM::scoring_usage(results)
    expected <- do.call(rbind, lapply(requests, function(req) {
      do.call(rbind, lapply(req$tasks, function(task) {
        data.frame(task_id = task$task_id, item_id = task$item_id, trait_id = task$trait_id)
      }))
    }))
    rows <- results$results
    scientific <- rows[c("item_id", "trait_id", "category_label")]
    index <- match(expected$task_id, rows$task_id)
    stopifnot(nrow(rows) == nrow(expected), !anyNA(index), !anyDuplicated(index),
              all(rows$status == "complete"), all(!is.na(rows$category_label)),
              identical(rows$item_id[index], expected$item_id),
              identical(rows$trait_id[index], expected$trait_id))
  } else {
    pairs <- readRDS(file.path(folder, "pairs.rds"))
    results <- pairwiseLLM::read_pairwise_live_run(witness$reference, pairs, backend)
    usage <- pairwiseLLM::pairwise_request_usage(results)
    rows <- results$scientific
    scientific <- rows[c("pair_uid", "winner_id", "winner_pos")]
    index <- match(pairs$pair_uid, rows$pair_uid)
    stopifnot(nrow(rows) == nrow(pairs), !anyNA(index), !anyDuplicated(index),
              sum(pairwiseLLM::pairwise_coverage(pairs, results)$comparisons$admitted) ==
                witness$requests,
              all(vapply(seq_len(nrow(pairs)), function(i) {
                pos <- rows$winner_pos[index[i]]
                !is.na(pos) && pos %in% 1:2 &&
                  identical(rows$winner_id[index[i]], pairs$presented_order[[i]][pos])
              }, logical(1L))))
  }
  stopifnot(nrow(usage) == witness$requests, !anyNA(usage$attempt_id),
            !anyDuplicated(usage$attempt_id), !anyDuplicated(usage$request_uid),
            all(!is.na(usage$input_tokens)), all(!is.na(usage$output_tokens)))
  cat(jsonlite::toJSON(list(
    source_manifest_sha256 = witness$source_manifest_sha256,
    scientific = scientific,
    usage = usage[c("attempt_id", "request_uid", "input_tokens", "output_tokens")]
  ), auto_unbox = TRUE), "\n")
}
