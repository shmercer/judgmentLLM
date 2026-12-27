# Run from new private scratch with both installed R packages, a registered backend,
# and Internet sockets blocked. Modes exercise the installed teaching scripts.
args <- commandArgs(trailingOnly = TRUE)
phase <- args[[1L]]
lesson <- function(package, file, mode) {
  local <- new.env()
  local$commandArgs <- function(...) mode
  sys.source(system.file("examples", file, package = package), envir = local)
  local
}
direct <- function(...) lesson("rubricLLM", "researcher-scoring.R", c(...))
compare <- function(...) lesson("pairwiseLLM", "researcher-comparison.R", c(...))
select <- function(index, mode) index[index$prompt_id == "bridge" & index$mode == mode, , drop = FALSE]

if (phase %in% c("direct-live", "comparison-live", "comparison-partial")) {
  python <- Sys.getenv("JUDGMENTLLM_FIXTURE_PYTHON", unset = Sys.getenv("PACKAGE_H_FIXTURE_PYTHON"))
  transport <- Sys.getenv("JUDGMENTLLM_FIXTURE_TRANSPORT", unset = Sys.getenv("PACKAGE_H_FIXTURE_TRANSPORT"))
  stopifnot(file.exists(python), file.exists(transport))
  launcher <- file.path(getwd(), "judgmentllm")
  case <- if (phase == "comparison-partial") "partial" else "complete"
  writeLines(c("#!/bin/sh",
    paste("exec", shQuote(python), "-I", shQuote(transport), case, '"$@"')), launcher)
  Sys.chmod(launcher, "0700")
  options(rubricllm.backend = launcher, pairwisellm.backend = launcher)
  Sys.setenv(OPENAI_API_KEY = "offline-test-value", ANTHROPIC_API_KEY = "offline-test-value")
  if (phase == "direct-live") {
    l <- direct("local", "live")
    rubricLLM::resume_scoring(l$run, progress = FALSE)
    entry <- select(l$read_scoring_index(), "live")
    cut <- rubricLLM::read_scoring_live_results(entry$reference)
    id <- cut$provenance$bundle_id
    l$remember_scoring_run(entry$prompt_id, entry$mode, entry$run_id, entry$reference, id)
    stopifnot(sum(l$export_scoring_cut(l$open_scoring_cut(select(l$read_scoring_index(), "live")),
                               select(l$read_scoring_index(), "live"))$status == "admitted") == 2L)
    stopifnot(any(nzchar(rubricLLM::as_score_table(cut)$explanation)))
    repeated <- direct("local", "live")
    stopifnot(identical(select(repeated$read_scoring_index(), "live")$cut_id, id))
    alternate <- direct("local", "bulk_live")
    stopifnot(identical(select(alternate$read_scoring_index(), "live")$cut_id, id))
  } else {
    mode <- if (phase == "comparison-partial") "bulk_live" else "live"
    l <- compare("local", mode)
    pairwiseLLM::resume_pairwise_live_run(l$run$saved_reference, progress = FALSE)
    entry <- select(l$read_comparison_index(), mode)
    cut <- pairwiseLLM::read_pairwise_live_run(entry$reference)
    id <- cut$provenance$manifest$bundle_id
    l$remember_comparison_run(entry$prompt_id, entry$mode, entry$run_id, entry$reference, id)
    entry <- select(l$read_comparison_index(), mode)
    opened <- l$open_comparison_cut(entry)
    stopifnot(identical(cut$scientific, opened$scientific),
              identical(pairwiseLLM::pairwise_request_usage(cut), pairwiseLLM::pairwise_request_usage(opened)))
    estimate <- l$export_comparison_cut(opened, entry)
    if (phase == "comparison-partial") {
      prefix <- file.path(l$study_path, paste("bridge", mode, "reason", id, sep = "-"))
      roster <- utils::read.csv(paste0(prefix, "-roster.csv"),
                                colClasses = c(item_id = "character"))
      stopifnot(is.null(estimate), !file.exists(paste0(prefix, "-estimates.csv")),
                identical(roster$item_id[!roster$represented], "002"), nrow(opened$model) == 2L,
                setequal(unique(c(opened$model$A_id, opened$model$B_id)), c("001", "010")))
    } else {
      stopifnot(nrow(opened$model) == 6L, nrow(estimate) == 3L,
                all(is.finite(estimate$se)), all(is.finite(estimate$reliability)))
      repeated <- compare("local", "live")
      stopifnot(identical(select(repeated$read_comparison_index(), "live")$cut_id, id))
      alternate <- compare("local", "bulk_live")
      stopifnot(identical(select(alternate$read_comparison_index(), "live")$cut_id, id))
    }
  }
  Sys.unsetenv(c("OPENAI_API_KEY", "ANTHROPIC_API_KEY"))
} else if (phase == "choice") {
  l <- compare("local", "native_choice")
  first <- select(l$read_comparison_index(), "native_choice")
  status <- pairwiseLLM::pairwise_decisions_status(first$reference)
  stopifnot(status$data$results == 0L)
  cut <- pairwiseLLM::publish_pairwise_decisions_result_cut(reference = first$reference)
  l$remember_comparison_run(first$prompt_id, first$mode, first$run_id, first$reference,
                            cut$provenance$handoff_sha256, cut$provenance$destination)
  repeated <- compare("local", "native_choice")
  second <- select(repeated$read_comparison_index(), "native_choice")
  stopifnot(identical(first$run_id, second$run_id), identical(first$reference, second$reference),
            identical(second$cut_id, cut$provenance$handoff_sha256))
  reopened <- repeated$open_comparison_cut(second)
  stopifnot(nrow(reopened$scientific) == 6L, nrow(reopened$model) == 0L)
} else if (phase == "batch") {
  d <- direct("local", "batch_native")
  r <- select(d$read_scoring_index(), "batch_native")
  rubricLLM::stop_scoring(d$run)
  cut <- rubricLLM::collect_scoring_batch(r$reference, save_reference = TRUE, advance_waves = FALSE)
  if (length(attr(cut, "bundle_id"))) {
    stopifnot(identical(attr(cut, "cut_kind"), "original"))
    d$remember_scoring_run(r$prompt_id, r$mode, r$run_id, r$reference, attr(cut, "bundle_id"),
                           cut_kind = attr(cut, "cut_kind"))
    r <- select(d$read_scoring_index(), "batch_native")
    coverage <- d$export_scoring_cut(d$open_scoring_cut(r), r)
    stopifnot(all(coverage$status == "not_submitted"), all(is.na(coverage$result_status)))
  } else stopifnot(is.na(r$cut_id))
  c <- compare("local", "batch_native")
  r <- select(c$read_comparison_index(), "batch_native")
  pairwiseLLM::stop_pairwise_batch(r$reference)
  cut <- pairwiseLLM::collect_pairwise_batch(r$reference, advance_waves = FALSE)
  stopifnot(length(cut$result_cut$bundle_id) == 1L)
  c$remember_comparison_run(r$prompt_id, r$mode, r$run_id, r$reference, cut$result_cut$bundle_id)
  r <- select(c$read_comparison_index(), "batch_native")
  opened <- c$open_comparison_cut(r)
  stopifnot(nrow(opened$model) == 0L, is.null(c$export_comparison_cut(opened, r)))
} else stop("Choose direct-live, comparison-live, comparison-partial, choice or batch.")
cat("PASS", phase, "\n")
