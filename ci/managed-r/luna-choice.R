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
  prepared <- prepare_pairwise_decisions_run(spec, "luna-choice", "store",
                                             reference = reference, progress = FALSE)
  stopifnot(prepared$status$run_status == "submitted", prepared$status$data$planned_requests == 8L)
} else if (phase == "run") {
  start <- start_pairwise_decisions_run(reference, progress = FALSE)
  stopifnot(start$run_status == "completed", start$data$results == 8L)
  resume <- resume_pairwise_decisions_run(reference, progress = FALSE)
  stopifnot(resume$run_status == "completed", resume$data$results == 8L)
} else if (phase == "publish") {
  cut <- publish_pairwise_decisions_result_cut(reference = reference, destination = "published",
                                              reference_out = "cut.json", progress = FALSE)
  usage <- pairwise_request_usage(cut)
  stopifnot(nrow(cut$scientific) == 8L, all(cut$scientific$status == "accepted"),
    all(cut$scientific$winner_pos == 2L), all(cut$scientific$confidence == 0.7),
    identical(cut$scientific$winner_id, vapply(cut$scientific$presented_order, `[[`, "", 2L)),
    nrow(usage) == 8L, !anyDuplicated(usage$attempt_id))
  saveRDS(list(scientific = cut$scientific, usage = usage), "expected.rds")
} else if (phase == "reopen") {
  stopifnot(file.rename("store", "inactive-store"))
  old <- readRDS("expected.rds")
  cut <- import_pairwise_decisions_result_cut("cut.json", progress = FALSE)
  stopifnot(identical(cut$scientific, old$scientific), identical(pairwise_request_usage(cut), old$usage))
} else stop("Unknown Luna Choice fixture phase.")
