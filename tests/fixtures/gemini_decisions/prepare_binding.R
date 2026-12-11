stopifnot(requireNamespace("jsonlite", quietly = TRUE))
args <- commandArgs(trailingOnly = TRUE)
console <- args[[1]]
config <- c("--config", args[[2]])
address <- c("--run", "001", "--store", args[[3]])

invoke <- function(command, args, code = 0L) {
  diagnostics <- tempfile()
  on.exit(unlink(diagnostics))
  output <- suppressWarnings(system2(console, shQuote(c(command, args, "--json")),
                                    stdout = TRUE, stderr = diagnostics))
  exit <- attr(output, "status")
  if (is.null(exit)) exit <- 0L
  stopifnot(identical(exit, code))
  control <- jsonlite::fromJSON(paste(output, collapse = "\n"), simplifyVector = FALSE)
  stopifnot(identical(control$schema_version, 1L),
            identical(control$command, paste(command, collapse = " ")),
            identical(control$status, if (code == 0L) "ok" else "error"))
  control
}

plan <- function() {
  binding <- invoke("plan", c(config, "--preparation-binding"))$data$preparation_binding
  stopifnot(identical(binding$binding_version, 1L), identical(binding$provider, "gemini"),
            identical(binding$endpoint, "decisions"), is.character(binding$config_sha256),
            grepl("^[0-9a-f]{64}$", binding$config_sha256))
  c("--expect-provider", "gemini", "--expect-endpoint", "decisions",
    "--expect-config-sha256", binding$config_sha256)
}

original <- plan()
stopifnot(!dir.exists(args[[3]]))
identity <- invoke(c("runs", "prepare-identity"), address)
saved <- c("--preparation-identity", identity$data$preparation_identity)
cat("\n", file = args[[2]], append = TRUE)
prepare <- c("runs", "prepare")
failed <- invoke(prepare, c(config, address, saved, original), 2L)
stopifnot(identical(failed$error$category, "validation"), length(failed$data) == 0L)
prepared <- invoke(prepare, c(config, address, saved, plan()))
proof <- invoke(c("runs", "preparation-proof"), c(address, saved))
stopifnot(identical(prepared$run_id, "001"), identical(proof$run_id, "001"),
          identical(prepared$run_status, "submitted"),
          identical(prepared$data$decisions$known_invocations, 0L),
          identical(proof$data$preparation_identity, identity$data$preparation_identity),
          identical(proof$data$source_manifest_sha256, prepared$data$preparation$source_manifest_sha256))
cat("Decisions prepare binding passed\n")
