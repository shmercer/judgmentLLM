# Use origin for the POSIX fixture in private, empty R user data.
# Use registered for the retained sealed Linux installation, without changing it.
phase <- commandArgs(trailingOnly = TRUE)[1L]
clients <- list(rubricLLM = rubricLLM::rubricllm_backend, pairwiseLLM = pairwiseLLM::pairwisellm_backend)

if (identical(phase, "registered")) {
  first <- rubricLLM::check_setup(details = TRUE)
  second <- pairwiseLLM::check_setup(details = TRUE)
  stopifnot(identical(first$backend$executable, second$backend$executable),
            identical(first$build$status, "verified"), identical(second$build$status, "verified"))
  cat("Both packages automatically discovered the unchanged sealed registration.\n")
} else if (identical(phase, "origin")) {
  stopifnot(.Platform$OS.type == "unix")
  data <- tools::R_user_dir("judgmentllm", "data")
  managed <- file.path(data, "installations")
  damaged <- file.path(managed, "damaged", "env", "bin")
  sibling <- paste0(managed, "-external")
  outside <- file.path(data, "entry")
  for (path in c(damaged, sibling, outside)) {
    stopifnot(dir.create(path, recursive = TRUE, mode = "0700"))
  }
  fixture <- file.path(sibling, "judgmentllm")
  writeLines(c("#!/bin/sh", "exit 41"), fixture)
  stopifnot(Sys.chmod(fixture, "0700"))
  damaged_console <- file.path(damaged, "judgmentllm")
  root_alias <- file.path(data, "managed-alias")
  entry_link <- file.path(outside, "via-managed")
  through <- file.path(outside, "through-alias")
  directory_hop <- file.path(outside, "directory-hop")
  stopifnot(file.symlink(fixture, damaged_console),
            file.symlink(managed, root_alias),
            dir.create(entry_link, mode = "0700"),
            file.symlink(damaged_console, file.path(entry_link, "judgmentllm")),
            dir.create(through, mode = "0700"),
            file.symlink(file.path(managed, "damaged"), directory_hop),
            file.symlink(file.path(directory_hop, "env", "bin", "judgmentllm"),
                         file.path(through, "judgmentllm")))
  stopifnot(file.symlink(fixture, file.path(outside, "judgmentllm")))

  for (package in names(clients)) {
    check <- clients[[package]]
    probes <- new.env()
    probes$paths <- character()
    withr::local_options(stats::setNames(list(NULL), paste0(tolower(package), ".backend")))
    path_guard <- getFromNamespace("judgment_external_console_path", package)
    lexical_guard <- getFromNamespace("judgment_path_below", package)
    stopifnot(lexical_guard("c:/USER/Installations/run/judgmentllm.exe", "C:/User/installations", TRUE),
              lexical_guard("C:\\User\\Installations\\tool.exe", "c:/user/installations", TRUE),
              !lexical_guard("C:/User/installations-old/tool.exe", "c:/user/installations", TRUE),
              lexical_guard(as.character(fs::path_norm("C:/User/else/../Installations/tool.exe")),
                            "c:/user/installations", TRUE))
    stopifnot(identical(path_guard(fixture), normalizePath(fixture)),
              identical(path_guard(file.path(outside, "judgmentllm")), normalizePath(fixture)),
              is.null(withr::with_dir(managed, path_guard("../installations-external/judgmentllm"))))
    for (location in c(damaged, file.path(root_alias, "damaged", "env", "bin"),
                       file.path(damaged, ".", "..", "bin"), entry_link, through,
                       file.path(managed, "..", basename(sibling)))) {
      stopifnot(is.null(path_guard(file.path(location, "judgmentllm"))))
      for (managed_mode in c(FALSE, TRUE)) {
        invisible(withr::with_envvar(c(PATH = location), {
          failure <- tryCatch(testthat::with_mocked_bindings(
            check(managed = managed_mode),
            run_backend_process = function(...) stop("Rejected path reached the probe"),
            .package = package), error = identity)
          stopifnot(inherits(failure, paste0(tolower(package), "_backend_not_found")))
        }))
      }
    }

    probe <- function(executable, ...) {
      probes$paths <- c(probes$paths, executable)
      list(status = 0L, stdout = "judgmentllm 0.1.0a3\n")
    }
    external <- withr::with_envvar(c(PATH = outside), testthat::with_mocked_bindings(
      check(), run_backend_process = probe, .package = package))
    explicit <- withr::with_envvar(c(PATH = damaged), testthat::with_mocked_bindings(
      check(executable = damaged_console), run_backend_process = probe, .package = package))
    stopifnot(identical(external$executable, normalizePath(fixture)),
              identical(explicit$executable, normalizePath(fixture)),
              identical(probes$paths, rep(normalizePath(fixture), 2L)))
  }
  cat("Both automatic probe paths refused managed origins, aliases, dot paths and indirect entry. External and explicit controls passed.\n")
} else stop("Use origin or registered.")
