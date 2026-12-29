# Run with an empty test data location, the exact local kit, and no credentials.
args <- commandArgs(TRUE)
stopifnot(.Platform$OS.type != "windows", length(args) == 2L,
          args[[1L]] %in% c("rubricLLM", "pairwiseLLM"),
          args[[2L]] %in% c("0002", "0022"))
package <- args[[1L]]
inherited_umask <- as.octmode(args[[2L]])
stopifnot(identical(Sys.umask(), inherited_umask))
bundle <- normalizePath(Sys.getenv("JUDGMENTLLM_BACKEND_BUNDLE", unset = Sys.getenv("PACKAGE_H_BUNDLE")),
                        mustWork = TRUE)
data <- tools::R_user_dir("judgmentllm", "data")
root <- file.path(data, "installations")
stopifnot(!dir.exists(root) || !length(list.files(root, all.files = TRUE, no.. = TRUE)))
installer <- getExportedValue(package, "install_backend")
manifest <- jsonlite::read_json(system.file("backend-release.json", package = package,
                                          mustWork = TRUE))

check_researcher_data_parent <- function() {
  previous <- Sys.getenv("R_USER_DATA_DIR", unset = NA_character_)
  on.exit(if (is.na(previous)) Sys.unsetenv("R_USER_DATA_DIR") else
    Sys.setenv(R_USER_DATA_DIR = previous))
  shared <- tempfile("shared-r-parent-", tmpdir = normalizePath(tempdir()))
  stopifnot(dir.create(shared, mode = "0700"), Sys.chmod(shared, "0775", use_umask = FALSE))
  on.exit(unlink(shared, recursive = TRUE), add = TRUE)
  data <- file.path(shared, "researcher-data")
  Sys.setenv(R_USER_DATA_DIR = data)
  failure <- tryCatch(installer(bundle = bundle), error = identity)
  stopifnot(inherits(failure, "error"), grepl(shared, conditionMessage(failure), fixed = TRUE),
            grepl("R_USER_DATA_DIR", conditionMessage(failure), fixed = TRUE),
            !file.exists(data), file.info(shared)$mode == as.octmode("0775"),
            identical(Sys.umask(), inherited_umask))
}
check_researcher_data_parent()

corrupted <- tempfile(fileext = ".zip")
stopifnot(file.copy(bundle, corrupted))
connection <- file(corrupted, "r+b")
writeBin(as.raw(0L), connection)
close(connection)
failure <- tryCatch(installer(bundle = corrupted), error = identity)
unlink(corrupted)
stopifnot(inherits(failure, "error"),
          grepl("failed integrity verification", conditionMessage(failure), fixed = TRUE),
          identical(Sys.umask(), inherited_umask))
failed_dirs <- list.dirs(root, recursive = FALSE)
stopifnot(length(failed_dirs) == 1L,
          !file.exists(file.path(failed_dirs, "bundle.zip")),
          !file.exists(file.path(failed_dirs, "complete.json")))

installed <- installer(bundle = bundle)
stopifnot(identical(installed$status, "installed"),
          identical(installed$identity$package_payload_sha256, manifest$payload_sha256),
          identical(Sys.umask(), inherited_umask))
generations <- setdiff(list.dirs(root, recursive = FALSE), failed_dirs)
stopifnot(length(generations) == 1L, file.exists(file.path(generations, "complete.json")),
          !file.exists(file.path(generations, "bundle.zip")))
files <- fs::dir_info(file.path(generations, "env"), recurse = TRUE, all = TRUE)
regular <- files$type == "file"
module <- endsWith(as.character(files$path), "/site-packages/judgmentllm/__init__.py")
stopifnot(any(regular), all(bitwAnd(as.integer(files$permissions[regular]), 18L) == 0L),
          sum(module) == 1L, bitwAnd(as.integer(files$permissions[module]), 63L) == 0L,
          bitwAnd(as.integer(file.info(generations)$mode), 63L) == 0L)
direct <- rubricLLM::check_setup(details = TRUE)
comparative <- pairwiseLLM::check_setup(details = TRUE)
stopifnot(identical(direct$build$status, "verified"),
          identical(comparative$build$status, "verified"),
          identical(direct$backend$executable, comparative$backend$executable),
          startsWith(direct$backend$executable, paste0(normalizePath(generations), "/")))
reused <- installer(bundle = bundle)
stopifnot(identical(reused$status, "reused"),
          identical(reused$identity$package_payload_sha256, manifest$payload_sha256),
          identical(Sys.umask(), inherited_umask),
          setequal(list.dirs(root, recursive = FALSE), c(failed_dirs, generations)))
cat("PASS", package, "public install, integrity refusal, umask restoration and reuse under",
    args[[2L]], "\n")
