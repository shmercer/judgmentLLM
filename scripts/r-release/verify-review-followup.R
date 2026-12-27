# Run from private scratch with the exact installed R packages and backend.
# All four phases use local or simulated work. None submits a provider request.
phase <- commandArgs(trailingOnly = TRUE)[1L]

if (identical(phase, "decisions")) {
  lesson <- new.env()
  sys.source(system.file("examples", "researcher-scoring.R", package = "rubricLLM"), lesson)
  synthetic <- rubricLLM::scoring_spec("mock", "synthetic", "offline-live",
    lesson$input, lesson$rubric, schema_version = 4L,
    execution = rubricLLM::execution_spec("live"))
  lost <- tryCatch(testthat::with_mocked_bindings(
    rubricLLM::score_responses(synthetic, "decisions-original"),
    publish_grouped_decisions_proof = function(...) stop("Simulated loss before saving the proof"),
    .package = "rubricLLM"), error = identity)
  stopifnot(identical(conditionMessage(lost), "Simulated loss before saving the proof"))
  staged <- rubricLLM::read_scoring_run("decisions-original")
  stopifnot(is.character(staged$preparation_identity), is.null(staged$source_manifest_sha256))
  recovered <- testthat::with_mocked_bindings(
    rubricLLM::score_responses(synthetic, "decisions-original"),
    start_grouped_decisions = function(...) stop("Repeat attempted to start"),
    .package = "rubricLLM")
  status <- rubricLLM::scoring_status(recovered)
  stopifnot(identical(recovered$run_id, staged$run_id),
            identical(recovered$preparation_identity, staged$preparation_identity),
            identical(recovered$source_manifest_sha256, status$data$preparation$source_manifest_sha256),
            status$data$decisions$known_invocations == 0L, status$data$results == 0L)
  cat("Named Decisions recovered the original sealed proof before any invocation.\n")
} else if (identical(phase, "deadline")) {
  for (inspect in c(TRUE, FALSE)) {
    clock <- new.env()
    clock$now <- 100
    observe <- function(deadline) {
      stopifnot(identical(deadline, clock$first), deadline$at - clock$now == 1)
    }
    failure <- tryCatch(testthat::with_mocked_bindings(
      pairwiseLLM::retry_pairwise_batch("original-path", timeout = 10, inspect = inspect,
        wait_seconds = if (!inspect) 19, progress = FALSE),
      pairwise_elapsed_clock = function() clock$now,
      pairwise_verify_native_batch_reference = function(reference, executable, deadline) {
        stopifnot(deadline$at == 110)
        clock$first <- deadline
        clock$now <- 109
        list(run_id = "original", kind = "fixture", store = getwd())
      },
      pairwise_is_study_batch = function(...) TRUE,
      pairwise_study_batch_backend = function(executable, pin, ref, execution_deadline) {
        observe(execution_deadline)
        list(backend = list(executable = "unused"))
      },
      pairwise_managed_retry_capable = function(backend, execution_deadline) {
        observe(execution_deadline)
        TRUE
      },
      pairwise_batch_run_directory = function(...) getwd(),
      pairwise_batch_source_manifest = function(...) list(manifest = list(generation = list(provider = "mock"))),
      pairwise_verify_native_batch_manifest = function(...) NULL,
      pairwise_study_batch_target = function(ref, backend, execution_deadline, on_progress) {
        observe(execution_deadline)
        list(args = c("--run=original", "--json"), manifest = list(generation = list(provider = "mock")))
      },
      pairwise_run_backend_operation = function(ref, executable, args, execution_deadline, ...) {
        observe(execution_deadline)
        polling <- grep("^--wait-seconds=", args, value = TRUE)
        if (inspect) stopifnot(length(polling) == 0L)
        else stopifnot(identical(as.numeric(sub("^--wait-seconds=", "", polling)), 19))
        stop("Reached the simulated subprocess with one second remaining")
      },
      .package = "pairwiseLLM"), error = identity)
    stopifnot(identical(conditionMessage(failure), "Reached the simulated subprocess with one second remaining"))
  }
  cat("Inspection and dispatch share the entry deadline. Provider polling retains its own window.\n")
} else if (identical(phase, "tutorial")) {
  # Invoke as "tutorial local batch_native" to exercise the lesson's public path.
  tutorial <- system.file("examples", "researcher-comparison.R", package = "pairwiseLLM")
  original <- readLines(tutorial, warn = FALSE)
  seen <- new.env()
  seen$calls <- 0L
  run <- function(path) {
    failure <- tryCatch(testthat::with_mocked_bindings(
      sys.source(path, envir = new.env()),
      prepare_pairwise_batch = function(spec, ...) {
        seen$calls <- seen$calls + 1L
        stop("Reached the public preparation boundary")
      }, .package = "pairwiseLLM"), error = identity)
    conditionMessage(failure)
  }
  stopifnot(identical(run(tutorial), "Reached the public preparation boundary"))
  stopifnot(identical(run(tutorial), "Reached the public preparation boundary"))
  edits <- list(
    responses = c("Keep it. Pupils cross the bridge to get to school.",
                  "My edited response: reserve the bridge for pedestrians."),
    pairs = c('ID1 = c("010", "001", "010"), ID2 = c("001", "002", "002")',
              'ID1 = c("001", "001", "010"), ID2 = c("010", "002", "002")')
  )
  for (kind in names(edits)) {
    edit <- edits[[kind]]
    modified <- gsub(edit[1L], edit[2L], original, fixed = TRUE)
    stopifnot(!identical(original, modified))
    writeLines(modified, "edited-tutorial.R")
    before <- digest::digest(file.path("footbridge-comparison-study", paste0("bridge-", kind, ".jsonl")),
                             file = TRUE, algo = "sha256")
    stopifnot(grepl(paste0("Authored input changed: bridge-", kind, ".jsonl"),
                    run("edited-tutorial.R"), fixed = TRUE))
    after <- digest::digest(file.path("footbridge-comparison-study", paste0("bridge-", kind, ".jsonl")),
                            file = TRUE, algo = "sha256")
    stopifnot(identical(before, after), seen$calls == 2L)
  }
  cat("Identical lesson inputs were reused. Edited text and presentation order were rejected before preparation.\n")
} else if (identical(phase, "posix")) {
  stopifnot(.Platform$OS.type == "unix")
  setup <- rubricLLM::check_setup(details = TRUE)
  console <- setup$backend$executable
  stopifnot(setup$build$status == "verified",
            identical(pairwiseLLM::check_setup(details = TRUE)$backend$executable, console))
  generation <- dirname(dirname(dirname(console)))
  completion <- jsonlite::fromJSON(file.path(generation, "complete.json"))
  stopifnot(completion$schema_version == 2L, nchar(completion$launch_sha256) == 64L)
  python <- file.path(generation, "env", "bin", "python")
  original_link <- Sys.readlink(python)
  stopifnot(nzchar(original_link), file.exists(python))

  # A PATH entry pointing to a damaged managed generation is subject to the
  # same completion gate as ordinary discovery.
  Sys.setenv(PATH = paste(dirname(console), Sys.getenv("PATH"), sep = .Platform$path.sep))
  deny_probe <- function(...) stop("A damaged generation reached the launcher")
  rejected <- function() {
    direct <- testthat::with_mocked_bindings(rubricLLM::check_setup(),
      run_backend_process = deny_probe, .package = "rubricLLM")
    comparison <- testthat::with_mocked_bindings(pairwiseLLM::check_setup(),
      run_backend_process = deny_probe, .package = "pairwiseLLM")
    stopifnot(direct$build$status == "not_checked", comparison$build$status == "not_checked")
  }
  cfg <- file.path(generation, "env", "pyvenv.cfg")
  original <- readLines(cfg, warn = FALSE)
  outside <- file.path(getwd(), "outside")
  stopifnot(dir.create(outside, mode = "0700"))
  writeLines(sub("^home = .*", paste("home =", outside), original), cfg)
  rejected()
  writeLines(original, cfg)

  # The previous check resolved this route back into the installation.
  hop <- file.path(dirname(python), "fixture-hop")
  target <- normalizePath(python, mustWork = TRUE)
  stopifnot(file.symlink(target, file.path(outside, "python")),
            file.symlink(outside, hop), file.remove(python),
            file.symlink("fixture-hop/python", python))
  stopifnot(identical(normalizePath(python), target))
  rejected()
  stopifnot(file.remove(python, hop), file.symlink(original_link, python))

  site <- Sys.glob(file.path(generation, "env", "lib", "python*", "site-packages"))
  stopifnot(length(site) == 1L)
  outside_site <- file.path(outside, "site-packages")
  stopifnot(file.rename(site, outside_site), file.symlink(outside_site, site))
  rejected()
  stopifnot(file.remove(site), file.rename(outside_site, site))

  new_startup <- file.path(site, "sitecustomize.py")
  stopifnot(!file.exists(new_startup))
  writeLines("# Harmless addition to the sealed import directory.", new_startup)
  rejected()
  stopifnot(file.remove(new_startup))
  stopifnot(rubricLLM::check_setup(details = TRUE)$build$status == "verified")
  cat("Verified intended links. Refused external home, indirect escape, import redirection, and changed startup files before probing.\n")
} else stop("Use decisions, deadline, tutorial, or posix.")
