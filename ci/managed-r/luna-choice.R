# Exercise the sealed Luna Choice workflow in a fresh installed R session.
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
phase <- args[[1L]]
mode <- args[[2L]]
library(pairwiseLLM)
stopifnot(identical(normalizePath(getNamespaceInfo(asNamespace("pairwiseLLM"), "path")),
                    normalizePath(file.path(Sys.getenv("MANAGED_R_LIBRARY"), "pairwiseLLM"))))
options(pairwisellm.backend = normalizePath(Sys.getenv("MANAGED_R_CONSOLE"), mustWork = TRUE))
reference <- "prepared.json"
example <- new.env(parent = baseenv())
sys.source(system.file("examples", "study-handoff", "ordinary-decisions.R", package = "pairwiseLLM"),
           envir = example)
save_expected_occurrences <- function(prepared) {
  expected <- as.list(prepared$pairs[c("pair_uid", "trait_id")])
  expected$backend_pair_uid <- vapply(prepared$occurrences, function(row) row$pair$pair_uid, "")
  for (key in c("task_id", "question_key", "presentation_id")) {
    expected[[key]] <- vapply(prepared$occurrences, `[[`, "", key)
  }
  saveRDS(expected, "planned.rds")
}
if (phase == "prepare") {
  for (provider in c("openai", "gemini", "typesafe")) {
    route <- switch(provider, openai = c("decisions", "gpt-6-luna"),
      gemini = c("decisions", "gemini-decision-1"), typesafe = c("systemone", "jev-1.14.0"))
    grouped <- example$ordinary_decisions_spec(provider, route[[1L]], route[[2L]], mode = "bulk_live",
      grouping = list(mode = "auto", max_questions_per_request = 1L))
    rejected <- tryCatch(prepare_pairwise_decisions_run(grouped, reference = "grouped.json",
                           progress = FALSE), error = identity)
    stopifnot(inherits(rejected, "error"), !file.exists("grouped.json.prepare.json"))
  }
  spec <- example$ordinary_decisions_spec(mode = mode,
    grouping = list(mode = "single", max_questions_per_request = 1L))
  stopifnot(dir.create("store", mode = "0700"))
  lost <- file.exists("lose-luna-preparation")
  prepared <- tryCatch(prepare_pairwise_decisions_run(spec, "luna-choice", "store",
                                             reference = reference, progress = FALSE), error = identity)
  if (lost) {
    stopifnot(inherits(prepared, "pairwisellm_decisions_prepare_response_lost"),
              file.exists("lost-luna-preparation"),
              file.exists(paste0(prepared$reference, ".prepare.json")), !file.exists(reference))
    saveRDS(spec, "original-spec.rds")
  } else {
    stopifnot(prepared$status$run_status == "submitted", prepared$status$data$planned_requests == 8L)
    save_expected_occurrences(prepared)
  }
} else if (phase == "recover") {
  prepared <- prepare_pairwise_decisions_run(readRDS("original-spec.rds"), "luna-choice",
                                             "store", reference = reference, progress = FALSE)
  stopifnot(file.exists(reference), prepared$status$run_status == "submitted",
            prepared$status$data$planned_requests == 8L, !file.exists("wire.jsonl"))
  save_expected_occurrences(prepared)
} else if (phase == "run") {
  losing <- file.exists("lose-luna-transport")
  start <- tryCatch(start_pairwise_decisions_run(reference, progress = FALSE), error = identity)
  if (losing) {
    stopifnot(file.exists("lost-luna-transport"),
              inherits(start, "error") || start$run_status != "completed")
  } else {
    stopifnot(start$run_status == "completed", start$data$results == 8L)
    resume <- resume_pairwise_decisions_run(reference, progress = FALSE)
    stopifnot(resume$run_status == "completed", resume$data$results == 8L)
  }
} else if (phase == "continue") {
  resume <- resume_pairwise_decisions_run(reference, progress = FALSE)
  stopifnot(resume$data$results == 7L)
} else if (phase == "publish") {
  cut <- publish_pairwise_decisions_result_cut(reference = reference, destination = "published",
                                              reference_out = "cut.json", progress = FALSE)
  usage <- pairwise_request_usage(cut)
  rows <- cut$scientific
  expected <- readRDS("planned.rds")
  accepted <- rows$status == "accepted"
  lost <- file.exists("lost-luna-transport")
  adjudicated <- rows[accepted, , drop = FALSE]
  first <- vapply(adjudicated$presented_order, `[[`, "", 1L)
  stopifnot(nrow(rows) == 8L, sum(accepted) == if (lost) 7L else 8L,
    all(vapply(names(expected), function(name) identical(rows[[name]], expected[[name]]), logical(1L))),
    identical(rows$pair_uid, paste0("occurrence-", seq_len(8L))),
    !anyNA(rows$task_id), !anyDuplicated(rows$task_id),
    all(adjudicated$winner_pos == 2L), all(adjudicated$confidence == 0.7),
    all(adjudicated$p_first == 0.2), all(adjudicated$p_second == 0.8),
    all(adjudicated$p_left == ifelse(first == adjudicated$left_item_id, 0.2, 0.8)),
    all(adjudicated$p_right == ifelse(first == adjudicated$left_item_id, 0.8, 0.2)),
    identical(adjudicated$winner_id, vapply(adjudicated$presented_order, `[[`, "", 2L)),
    sum(!is.na(usage$observation_id)) == sum(accepted), !anyDuplicated(usage$attempt_id))
  if (lost) stopifnot(all(is.na(rows$p_first[!accepted])), all(is.na(rows$confidence[!accepted])))
  saveRDS(list(scientific = cut$scientific, usage = usage), "expected.rds")
} else if (phase == "reopen") {
  stopifnot(file.rename("store", "inactive-store"))
  old <- readRDS("expected.rds")
  cut <- import_pairwise_decisions_result_cut("cut.json", progress = FALSE)
  stopifnot(identical(cut$scientific, old$scientific), identical(pairwise_request_usage(cut), old$usage))
} else stop("Unknown Luna Choice fixture phase.")
