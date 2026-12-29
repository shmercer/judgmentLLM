# Offline release check. Use an isolated writable installation and empty project.
# In separate R sessions run reserve, verify-installed.R prepare and reopen,
# then attach and read. Use no backend overrides or bytecode environment fixes.
phase <- commandArgs(TRUE)
stopifnot(length(phase) == 1L, phase %in% c("reserve", "attach", "read"),
          !any(nzchar(Sys.getenv(c("RUBRICLLM_BACKEND", "PAIRWISELLM_BACKEND",
                                   "PYTHONDONTWRITEBYTECODE")))))
console <- rubricLLM::rubricllm_backend(managed = TRUE)$executable
stopifnot(identical(console, pairwiseLLM::pairwisellm_backend(managed = TRUE)$executable))
generation <- dirname(dirname(dirname(console)))
record <- file.path(generation, "complete.json")
release <- jsonlite::read_json(system.file("backend-release.json", package = "rubricLLM"))
kit <- release$platforms[[rubricLLM::check_setup()$platform$target]]
# Windows generations have short names. Select by the exact recorded kit.
matches <- Filter(function(folder) {
  completion <- file.path(folder, "complete.json")
  if (!file.exists(completion)) return(FALSE)
  info <- jsonlite::read_json(completion)
  identical(info$generation, basename(folder)) &&
    identical(info$asset_sha256, kit$sha256) &&
    identical(info$payload_sha256, release$payload_sha256)
}, list.dirs(dirname(generation), recursive = FALSE))
stopifnot(length(matches) == 1L, identical(matches[[1L]], generation))
inventory <- function() {
  files <- list.files(file.path(generation, c("env", "python")), recursive = TRUE,
                      all.files = TRUE, full.names = TRUE)
  vapply(c(record, files), function(path) digest::digest(file = path, algo = "sha256"), "")
}
cli <- function(...) {
  result <- processx::run(console, c("runs", ..., "--json"), timeout = 60)
  reply <- jsonlite::parse_json(result$stdout)
  stopifnot(identical(reply$status, "ok"))
  reply$data
}
moved <- "Moved project café"
if (phase == "reserve") {
  stopifnot(!any(file.exists(c("rubric-pilot", "comparison-batch", "cli-check.rds"))))
  before <- inventory()
  reserve <- function(store, run) {
    pending <- cli("project-reserve", "--store", store, "--run", run)
    stopifnot(identical(pending$state, "reserved"), nzchar(pending$original))
    pending$original
  }
  scoring <- reserve("rubric-pilot", "rubric")
  comparison <- reserve("comparison-batch", "pairwise")
  stopifnot(file.rename("rubric-pilot", "pending"), dir.create("rubric-pilot"))
  refusal <- processx::run(console, c("runs", "project-reserve", "--store", "rubric-pilot",
    "--run", "rubric", "--json"), error_on_status = FALSE, timeout = 60)
  stopifnot(refusal$status != 0L, identical(jsonlite::parse_json(refusal$stdout)$data$project_storage$code,
      "project_binding_conflict"), !length(list.files("rubric-pilot", all.files = TRUE, no.. = TRUE)),
    file.rename("rubric-pilot", "empty-replacement"), file.rename("pending", "rubric-pilot"),
    identical(inventory(), before))
  saveRDS(list(files = before, scoring = scoring, comparison = comparison), "cli-check.rds")
} else {
  previous <- readRDS("cli-check.rds")
  scoring <- rubricLLM::list_scoring_runs(if (phase == "attach") "rubric-pilot" else moved)
  comparison <- pairwiseLLM::list_pairwise_runs("comparison-batch")
  stopifnot(nrow(scoring) == 1L, nrow(comparison) == 1L,
    identical(scoring$saved_original, previous$scoring),
    identical(comparison$saved_original, previous$comparison))
  if (phase == "attach") {
    invisible(cli("project-list"))
    stopifnot(!file.exists(moved), file.rename("rubric-pilot", moved))
    attached <- cli("project-attach", "--store", moved, "--run", scoring$run_id,
                    "--original", previous$scoring)
    stopifnot(identical(attached$original, previous$scoring))
  } else {
    original <- rubricLLM::read_scoring_run(moved)
    batch <- pairwiseLLM::pairwise_batch_status("comparison-batch")
    stopifnot(identical(original$run_id, scoring$run_id),
      rubricLLM::preview_scoring_live(original, "010")$availability == "exact",
      identical(batch$reference, readRDS("batch-reference-expectation.rds")),
      batch$data$batch$accepted_jobs == 0L)
  }
  stopifnot(identical(inventory(), previous$files))
}
cat("Verified direct CLI and automatic discovery in both R packages during", phase, "\n")
