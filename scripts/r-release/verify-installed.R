# Credential-free acceptance of the installed public R interfaces.
# Run each phase in a separate R session from the same private working directory.
phase <- commandArgs(TRUE)
stopifnot(length(phase) == 1L)
if (phase == "install") {
  bundle <- Sys.getenv("JUDGMENTLLM_BACKEND_BUNDLE", unset = Sys.getenv("PACKAGE_H_BUNDLE"))
  installed <- rubricLLM::install_backend(bundle = bundle)
  stopifnot(installed$status %in% c("reused", "installed"))
} else if (phase == "windows-launch-chain") {
  stopifnot(.Platform$OS.type == "windows")
  verify_rubric <- getFromNamespace("judgment_windows_access", "rubricLLM")
  verify_pairwise <- getFromNamespace("judgment_windows_access", "pairwiseLLM")
  root <- tempfile("win-launch-", tmpdir = getwd())
  external <- tempfile("win-external-", tmpdir = getwd())
  stopifnot(verify_rubric(root, operation = "root"), verify_rubric(external, operation = "root"))
  scripts <- file.path(root, "env", "Scripts")
  runtime <- file.path(root, "python")
  stopifnot(dir.create(scripts, recursive = TRUE), dir.create(runtime))
  console <- file.path(scripts, "judgmentllm.exe")
  stopifnot(all(file.create(console, file.path(runtime, "python.exe"), file.path(external, "python.exe"))))
  config <- file.path(root, "env", "pyvenv.cfg")
  writeLines(paste("home =", normalizePath(runtime, winslash = "\\")), config)
  for (verify in list(verify_rubric, verify_pairwise)) {
    stopifnot(verify(console, root, final_file = TRUE, chain = TRUE))
  }
  writeLines(paste("home =", normalizePath(external, winslash = "\\")), config)
  for (verify in list(verify_rubric, verify_pairwise)) {
    stopifnot(verify(console, final_file = TRUE, strict = FALSE, chain = TRUE),
              !verify(console, root, final_file = TRUE, chain = TRUE))
  }
  cat("Native PowerShell verified the in-generation interpreter and refused an external managed home.\n")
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
    scoring_batch <- spec
    scoring_batch$execution <- rubricLLM::execution_spec(
      "batch_native", grouping = "independent", explanations = TRUE, cache_policy = "off"
    )
    rubricLLM::prepare_scoring_batch(scoring_batch, "rubric-batch")
    pairwise <- pairwise_tutorial
    inputs <- pairwiseLLM::write_pairwise_responses(pairwise$responses, "responses.jsonl")
    pairs <- pairwiseLLM::write_pairwise_pairs(pairwise$schedule, "pairs.jsonl")
    comparative <- pairwiseLLM::pairwise_spec(
      "anthropic", "messages", "claude-haiku-5-5", inputs, pairwise$criteria,
      pairs = pairs, capture = "full", prompt = pairwiseLLM::pairwise_prompt(structured_output = "native"),
      generation = pairwiseLLM::pairwise_generation(max_output_tokens = 2048L),
      execution = pairwiseLLM::pairwise_execution("live", cache_policy = "off")
    )
    live <- pairwiseLLM::prepare_pairwise_live(comparative, store = "comparison-live")
    stopifnot(pairwiseLLM::preview_pairwise_live(live$saved_reference,
      pairwise$schedule$pair_uid[[1L]])$availability == "exact")
    writeLines(live$saved_reference, "live-location.txt")
    comparative$execution <- pairwiseLLM::pairwise_execution("batch_native", cache_policy = "off")
    batch <- pairwiseLLM::prepare_pairwise_batch(comparative, pairwise$schedule, store = "comparison-batch")
    stopifnot(batch$data$batch$accepted_jobs == 0L)
    saveRDS(batch$reference, "batch-reference-expectation.rds")
    stopifnot(file.rename(file.path(batch$reference$store, "pairwise-batch.json"),
                          "interrupted-batch-reference.json"))
  } else if (phase == "reopen") {
    choice <- readLines("choice-location.txt")
    scoring <- rubricLLM::list_scoring_runs(path = "rubric-pilot")
    comparisons <- pairwiseLLM::list_pairwise_runs()
    stopifnot(nrow(scoring) >= 1L, nrow(comparisons) >= 1L)
    saved <- rubricLLM::read_scoring_run("rubric-pilot")
    stopifnot(rubricLLM::scoring_status(saved)$data$results == 0L)
    prepared <- pairwiseLLM::pairwise_decisions_status(choice)
    stopifnot(prepared$data$results == 0L)
    checked_cut <- function(step, operation) {
      # Retain diagnostic metadata without logging result paths or response text.
      if (.Platform$OS.type == "unix") {
        mode <- file.info(paste0(choice, ".result-cut"))$mode
        cat(sprintf("Decisions %s, mask %04o, export mode %04o\n",
                    step, as.integer(Sys.umask()), as.integer(mode)))
      }
      tryCatch(operation, error = function(e) {
        category <- e[["category"]]
        if (!is.character(category) || length(category) != 1L ||
            !category %in% c("validation", "execution", "not_found", "unsupported_capability")) {
          category <- "other"
        }
        message("Decisions ", step, " failed (", category, ")")
        # Do not let Rscript print the original condition or its call.
        quit(save = "no", status = 1L, runLast = FALSE)
      })
    }
    first <- checked_cut("publish", pairwiseLLM::publish_pairwise_decisions_result_cut(reference = choice))
    again <- checked_cut("recover", pairwiseLLM::import_pairwise_decisions_result_cut(choice))
    stopifnot(identical(first$scientific, again$scientific),
              identical(pairwiseLLM::pairwise_request_usage(first),
                        pairwiseLLM::pairwise_request_usage(again)))
    live_ref <- readLines("live-location.txt")
    cut <- pairwiseLLM::read_pairwise_live_run(live_ref)
    exact <- pairwiseLLM::read_pairwise_live_run(live_ref, bundle_id = cut$provenance$manifest$bundle_id)
    stopifnot(identical(cut$scientific, exact$scientific),
              identical(pairwiseLLM::pairwise_request_usage(cut), pairwiseLLM::pairwise_request_usage(exact)))
    stopifnot(rubricLLM::scoring_status("rubric-batch")$data$batch$accepted_jobs == 0L)
    batch <- pairwiseLLM::pairwise_batch_status("comparison-batch")
    stopifnot(identical(batch$reference, readRDS("batch-reference-expectation.rds")),
              batch$data$batch$accepted_jobs == 0L)
  } else if (phase == "windows-trust") {
    stopifnot(.Platform$OS.type == "windows")
    # Use the exact installed runtime to create a Windows mode-0700 directory.
    # All permissions below are confined to this witness's private scratch.
    verify_acl <- getFromNamespace("judgment_windows_access", "rubricLLM")
    root <- tempfile("win-private-", tmpdir = getwd())
    stopifnot(verify_acl(root, operation = "root"))
    generation <- dirname(dirname(dirname(direct$backend$executable)))
    python <- file.path(generation, "python", "python.exe")
    environment <- file.path(root, "env")
    processx::run(python, c("-I", "-c",
      "from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(mode=0o700)", environment))
    file <- file.path(environment, "inert.txt")
    writeLines("Inert Windows ACL control", file)
    stopifnot(verify_acl(environment, root, operation = "tree"),
              verify_acl(file, root, final_file = TRUE))
    icacls <- file.path(Sys.getenv("SystemRoot"), "System32", "icacls.exe")
    processx::run(icacls, c(file, "/grant", "*S-1-1-0:(W)"))
    tryCatch(stopifnot(!verify_acl(file, root, final_file = TRUE)),
             finally = processx::run(icacls, c(file, "/remove:g", "*S-1-1-0")))
    stopifnot(verify_acl(file, root, final_file = TRUE))
    cat("Windows Owner Rights and independent write-grant controls passed.\n")
  } else stop("Use install, prepare, reopen, windows-trust, or windows-launch-chain.")
}
