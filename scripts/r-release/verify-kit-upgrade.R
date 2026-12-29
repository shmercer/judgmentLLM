# Offline release test using two installed R libraries and an isolated user home.
# Start with the earlier a4 R packages and ZIP for 'prior'. Restart R in the
# same project and home with the new packages for 'upgrade', 'read' and 'old'.
# Pass the appropriate ZIP as argument two for 'prior' and 'upgrade' only.
args <- commandArgs(TRUE)
phase <- match.arg(args[[1L]], c("prior", "upgrade", "read", "old"))
stopifnot(!nzchar(Sys.getenv("PYTHONDONTWRITEBYTECODE")))
lesson <- function(package, file) {
  example <- new.env()
  sys.source(system.file("examples", file, package = package, mustWork = TRUE), example)
  example
}
pc <- lesson("pairwiseLLM", "researcher-comparison.R")
if (phase == "prior") {
  stopifnot(!file.exists("expected.rds"),
            rubricLLM::install_backend(bundle = args[[2L]])$status == "installed")
  old <- rubricLLM::rubricllm_backend(managed = TRUE)$executable
  dec <- pairwiseLLM::prepare_pairwise_decisions_run(pc$choice, store = "saved comparison")
  cut <- pairwiseLLM::publish_pairwise_decisions_result_cut(reference = dec$saved_reference)
  inputs <- pairwiseLLM::write_pairwise_responses(pc$responses, "responses.jsonl")
  pairs <- pairwiseLLM::write_pairwise_pairs(pc$schedule, "pairs.jsonl")
  spec <- pairwiseLLM::pairwise_spec(
    "anthropic", "messages", "claude-haiku-5-5", inputs, pc$criteria,
    pairs = pairs, capture = "full", prompt = pairwiseLLM::pairwise_prompt(structured_output = "native"),
    generation = pairwiseLLM::pairwise_generation(max_output_tokens = 2048L),
    execution = pairwiseLLM::pairwise_execution("batch_native", cache_policy = "off")
  )
  batch <- pairwiseLLM::prepare_pairwise_batch(spec, pc$schedule, store = "saved batch")
  pin <- "01e625eeaa30ece6253ba1ca91b625e91b7e5b87"
  stopifnot(batch$data$batch$accepted_jobs == 0L, dec$status$data$results == 0L,
            identical(dec$status$reference$backend$commit, pin),
            identical(batch$reference$backend$commit, pin))
  saveRDS(list(console = old, dec = dec$status$reference, location = dec$saved_reference,
               science = cut$scientific, usage = pairwiseLLM::pairwise_request_usage(cut),
               batch = batch$reference, crosswalk = batch$crosswalk, status = batch$data$batch),
          "expected.rds")
} else {
  saved <- readRDS("expected.rds")
  old <- saved$console
  if (phase == "upgrade") {
    stopifnot(pairwiseLLM::install_backend(bundle = args[[2L]])$status == "installed",
              rubricLLM::install_backend(bundle = args[[2L]])$status == "reused")
    sc <- lesson("rubricLLM", "researcher-scoring.R")
    refuse <- function(expr, path) {
      stopifnot(!file.exists(path))
      err <- tryCatch(expr, error = identity)
      stopifnot(inherits(err, "error"), grepl("launcher", conditionMessage(err)), !file.exists(path))
    }
    refuse(rubricLLM::prepare_scoring_live(sc$spec, "new score", backend = old), "new score")
    refuse(pairwiseLLM::prepare_pairwise_decisions_run(
      pc$choice, store = "new comparison", executable = old), "new comparison")
  } else {
    for (check in list(rubricLLM::check_setup, pairwiseLLM::check_setup)) {
      current <- check(details = TRUE)
      prior <- check(executable = old, details = TRUE)
      stopifnot(identical(current$backend$kit, "current"),
                !identical(current$backend$executable, old),
                identical(prior$backend$kit, "superseded"),
                current$build$status == "verified", prior$build$status == "verified")
    }
    selected <- if (phase == "old") old
    dec <- pairwiseLLM::pairwise_decisions_status("saved comparison", executable = selected)
    batch <- pairwiseLLM::pairwise_batch_status("saved batch", executable = selected)
    cut <- pairwiseLLM::import_pairwise_decisions_result_cut(saved$location, executable = selected)
    stopifnot(identical(dec$reference, saved$dec), dec$data$results == 0L,
              identical(batch$reference, saved$batch), identical(batch$crosswalk, saved$crosswalk),
              identical(batch$data$batch, saved$status), batch$data$batch$accepted_jobs == 0L,
              identical(cut$scientific, saved$science),
              identical(pairwiseLLM::pairwise_request_usage(cut), saved$usage))
  }
}
cat("Verified launcher upgrade phase", phase, "\n")
