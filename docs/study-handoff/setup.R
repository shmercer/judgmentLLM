# Source this file from your extracted RStudio project. Sourcing defines functions.
study_location <- function(folder = ".") {
  normalizePath(folder, winslash = "/", mustWork = TRUE)
}

backend_console_path <- function(destination) {
  file.path(destination,
    if (.Platform$OS.type == "windows") file.path("Scripts", "judgmentllm.exe") else
      file.path("bin", "judgmentllm"))
}

study_backend_path <- function(folder) {
  backend_console_path(file.path(folder, "local-backend"))
}

install_study_backend <- function(folder = ".") {
  folder <- study_location(folder)
  console <- install_reviewed_backend(folder, file.path(folder, "local-backend"))
  message("Restart RStudio, source setup.R, and run open_study().")
  invisible(console)
}

install_judgmentllm <- function(folder = ".") {
  folder <- study_location(folder)
  destination <- file.path(tools::R_user_dir("judgmentllm", "data"), "local-backend")
  console <- install_reviewed_backend(folder, destination)
  message("Run check_setup() in your R package to verify the local install.")
  invisible(console)
}

install_reviewed_backend <- function(folder, destination) {
  platform <- Sys.info()[["sysname"]]
  installer <- switch(platform, Linux = "install_linux.py", Darwin = "install_macos.py",
    Windows = "install_windows.py", stop("Use the study bundle for a supported computer."))
  bundle <- file.path(folder, "backend")
  interpreter <- file.path(bundle, "python",
    if (platform == "Windows") "python.exe" else file.path("bin", "python3.12"))
  script <- file.path(bundle, installer)
  manifest <- file.path(bundle, "manifest.json")
  console <- backend_console_path(destination)
  if (file.exists(console)) return(invisible(console))
  if (!all(file.exists(c(interpreter, script, manifest)))) {
    stop("Extract the complete study bundle for this computer and open its project folder.", call. = FALSE)
  }
  if (file.exists(destination)) {
    stop("The backend folder exists without a console. Share backend-setup.log with the maintainer.",
         call. = FALSE)
  }
  dir.create(dirname(destination), recursive = TRUE, mode = "0700", showWarnings = FALSE)
  log <- file.path(folder, "backend-setup.log")
  status <- system2(interpreter, shQuote(c(script, manifest, destination)),
                    stdout = log, stderr = log)
  if (!identical(status, 0L) || !file.exists(console)) {
    stop("Setup could not complete. Send backend-setup.log to the study maintainer.", call. = FALSE)
  }
  invisible(console)
}

open_study <- function(folder = ".", use_bundled_backend = FALSE) {
  folder <- study_location(folder)
  library_path <- file.path(folder, "r-library")
  expected_r <- file.path(folder, "r-version.txt")
  if (!dir.exists(library_path) || !file.exists(expected_r) ||
      !identical(readLines(expected_r, n = 1L, warn = FALSE), as.character(getRversion()))) {
    stop("Ask the maintainer for the prepared library for this computer and R version.", call. = FALSE)
  }
  if (any(c("rubricLLM", "pairwiseLLM") %in% loadedNamespaces())) {
    stop("Restart RStudio before opening the study, so both packages load from the bundle.", call. = FALSE)
  }
  .libPaths(c(library_path, .libPaths()))
  for (package in c("rubricLLM", "pairwiseLLM")) {
    if (!dir.exists(file.path(library_path, package))) {
      stop("The prepared R library is incomplete. Ask the maintainer for a fresh bundle.", call. = FALSE)
    }
  }
  manifest_path <- file.path(folder, "backend", "manifest.json")
  if (!file.exists(manifest_path)) {
    stop("Extract the complete study bundle for this computer.", call. = FALSE)
  }
  manifest <- jsonlite::read_json(manifest_path)
  if (!is.character(manifest$package_payload_sha256) ||
      !is.character(manifest$managed_runtime_profile_id)) {
    stop("The bundle could not be verified. Ask the maintainer for a fresh copy.", call. = FALSE)
  }
  if (use_bundled_backend) {
    console <- study_backend_path(folder)
    if (!file.exists(console)) {
      stop("Run install_study_backend() to finish setup for this study folder.", call. = FALSE)
    }
    console <- normalizePath(console, winslash = "/", mustWork = TRUE)
    options(rubricllm.backend = console, pairwisellm.backend = console)
  }
  rubric <- rubricLLM::check_setup(details = TRUE, quiet = TRUE)
  comparative <- pairwiseLLM::check_setup(details = TRUE, quiet = TRUE)
  same <- identical(rubric$build$status, "verified") &&
    identical(comparative$build$status, "verified") &&
    !is.null(rubric$build$managed) && !is.null(comparative$build$managed) &&
    identical(normalizePath(rubric$backend$executable, winslash = "/", mustWork = TRUE),
              normalizePath(comparative$backend$executable, winslash = "/", mustWork = TRUE)) &&
    identical(rubric$build$package_payload_sha256, manifest$package_payload_sha256) &&
    identical(rubric$build$package_payload_sha256, comparative$build$package_payload_sha256) &&
    identical(rubric$build$managed$managed_runtime_profile_id, manifest$managed_runtime_profile_id) &&
    identical(rubric$build$managed$managed_runtime_profile_id,
              comparative$build$managed$managed_runtime_profile_id)
  checks <- list(rubric = rubric, comparative = comparative)
  saveRDS(checks, file.path(folder, "setup-diagnostics.rds"))
  if (!same) {
    stop(paste("The two packages could not verify the backend for this study bundle.",
      "Restart RStudio and use open_study(use_bundled_backend = TRUE).",
      "If setup still fails, send setup-diagnostics.rds to the maintainer."), call. = FALSE)
  }
  message("Both study packages are ready in this RStudio session.")
  invisible(checks)
}
