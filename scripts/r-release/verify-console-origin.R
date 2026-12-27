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
  non_ascii <- paste0("caf", rawToChar(as.raw(c(195L, 169L))))
  damaged_name <- paste0("damaged-", non_ascii)
  damaged <- file.path(managed, damaged_name, "env", "bin")
  sibling <- paste0(managed, "-external-", non_ascii)
  outside <- file.path(data, "entry")
  foreign_write <- file.path(data, paste0("foreign-write-", non_ascii))
  for (path in c(damaged, sibling, outside, foreign_write)) {
    stopifnot(dir.create(path, recursive = TRUE, mode = "0700"))
  }
  fixture <- file.path(sibling, "judgmentllm")
  writeLines(c("#!/bin/sh", "printf 'judgmentllm 0.1.0a3\\n'"), fixture)
  stopifnot(Sys.chmod(fixture, "0700"))
  damaged_console <- file.path(damaged, "judgmentllm")
  root_alias <- file.path(data, "managed-alias")
  entry_link <- file.path(outside, "via-managed")
  through <- file.path(outside, "through-alias")
  directory_hop <- file.path(outside, "directory-hop")
  stopifnot(file.copy(fixture, file.path(foreign_write, "judgmentllm")),
            Sys.chmod(foreign_write, "0770"),
            file.symlink(fixture, damaged_console),
            file.symlink(managed, root_alias),
            dir.create(entry_link, mode = "0700"),
            file.symlink(damaged_console, file.path(entry_link, "judgmentllm")),
            dir.create(through, mode = "0700"),
            file.symlink(file.path(managed, damaged_name), directory_hop),
            file.symlink(file.path(directory_hop, "env", "bin", "judgmentllm"),
                         file.path(through, "judgmentllm")))
  stopifnot(file.symlink(fixture, file.path(outside, "judgmentllm")))

  for (package in names(clients)) {
    check <- clients[[package]]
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
              is.null(withr::with_dir(managed, path_guard(file.path("..", basename(sibling), "judgmentllm")))))
    for (location in c(damaged, file.path(root_alias, damaged_name, "env", "bin"),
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

    stopifnot(identical(path_guard(file.path(foreign_write, "judgmentllm")),
                        normalizePath(file.path(foreign_write, "judgmentllm"))))
    for (managed_mode in c(FALSE, TRUE)) {
      withr::with_envvar(c(PATH = foreign_write), {
        failure <- tryCatch(testthat::with_mocked_bindings(
          check(managed = managed_mode),
          run_backend_process = function(...) stop("Foreign-write path reached the probe"),
          .package = package), error = identity)
        stopifnot(inherits(failure, paste0(tolower(package), "_backend_not_found")))
      })
    }
    # Exercise the real public launch boundary for the harmless external fixture.
    external <- withr::with_envvar(c(PATH = outside), check())
    explicit <- withr::with_envvar(c(PATH = damaged), check(executable = damaged_console))
    stopifnot(identical(external$executable, normalizePath(fixture)),
              identical(explicit$executable, normalizePath(fixture)))
  }
  cat("Both automatic probe paths refused managed origins, aliases, dot paths and indirect entry. Non-ASCII external and explicit launches passed. Foreign-write locations were refused.\n")
} else stop("Use origin or registered.")
