# Build the shared backend for R

The coordinated R packages pin the same `backend-release.json` and include
identical copies of `scripts/r-release/backend-install.R`. Make the backend
wheel from a clean committed checkout. The backend release manifest names
the producer and does not depend on the hashes of R packages that pin it.
Record those package hashes in the coordinated distribution inventory.

Supply the retained standalone runtime and a directory of binary wheels
for each native target. The runtime names and exact fallback hashes are
recorded in `persistence/authority_runtime.py`. Apple Silicon requires a
reviewed archive hash and native qualification of the actual runtime.
Prepare each wheelhouse with the locked OpenAI, Anthropic, Google, and
TypeSafe extras. Include the cache extra when the release advertises it.
Keep the runtime and wheel license notices with the redistributed assets.

For the staged Package H Apple Silicon kit, use the previously exercised
`cpython-3.12.15+20261021-aarch64-apple-darwin-install_only_stripped.tar.gz`
with SHA-256 `7b8d00b751db21cea87dc551a8f8165147c5fbc5251d5537d7e5497dde00a219`.
It contains SQLite 3.53.1. Verify the loaded versions and the managed
runtime profile on native Apple Silicon for this exact kit. The archive
digest and a reproducible kit build establish artifact identity.

```sh
uv build --offline --wheel --out-dir /private/study-release/wheel
uv run --offline --no-sync python scripts/build_r_backend_release.py \
  --wheel /private/study-release/wheel/judgmentllm-0.1.0a3-py3-none-any.whl \
  --output /private/study-release/assets \
  --release-url https://github.com/shmercer/judgmentLLM/releases/download/package-h-study-1 \
  --kit linux-x86_64 /private/runtime.tar.gz /private/linux-wheelhouse
```

Repeat `--kit` for `windows-x86_64`, `macos-x86_64` and `macos-arm64` when
building coordinated candidates. Supply `--macos-arm64-sha256` for the latter.
A partial local build can exercise available native assets. Only advertise
platforms after the ordinary R and RStudio acceptance on those assets.

The archive contains regular files, the existing offline installer and wheel
manifest, and the pinned runtime. The R installer verifies the complete asset
before extracting it, installs using only the supplied wheels, and registers
the installation after the managed identity probe. A local copy of the exact
asset follows the same path through `install_backend(bundle = ...)`.
On POSIX, the installer creates each new generation and runs the bootstrap with
private file permissions. It restores the R session's umask on success or
failure.

## Build and qualify the coordinated R packages

Record the full source commit and source archive hash for each R package in
the distribution inventory. Build and hash the native R binaries separately
for every advertised R minor version and target. Use ordinary R package
build tooling on the corresponding native platform. Where an R binary is not
available, record the two full source commits for the pinned GitHub fallback.

Emit a copyable command for each qualified binary row. For example, the naming
template below shows the Windows x64 R 4.4 row. Substitute the immutable
release URL and exact filenames from the distribution inventory. Derive the
hard dependency list from both package DESCRIPTION files at release time.

```r
install.packages("pak")
pak::pkg_install(c(
  "cli", "curl", "digest", "dplyr", "filelock@>=1.0.2", "fs",
  "httr2@>=1.1.0", "jsonlite", "openssl", "processx@>=3.9.0",
  "rlang@>=1.3.0", "tibble", "tidyselect", "yaml"
), upgrade = FALSE, dependencies = NA)

release <- "https://github.com/shmercer/judgmentLLM/releases/download/<approved-tag>/"
install.packages(paste0(release, c(
  "rubricLLM-windows-x86_64-r4.4.zip",
  "pairwiseLLM-windows-x86_64-r4.4.zip"
)), repos = NULL, type = .Platform$pkgType)

rubricLLM::install_backend()
rubricLLM::check_setup(provider = "openai")
pairwiseLLM::check_setup(provider = "openai")
```

Emit separate Intel and Apple Silicon macOS rows for the qualified `.tgz`
assets. Use `remotes::install_github("shmercer/rubricLLM@<full-commit>",
dependencies = NA, upgrade = "never")` and the equivalent pairwiseLLM call for
source installation. The source path may require Rtools on Windows, Xcode
Command Line Tools and applicable compilers on macOS, or compilers and
development libraries such as libcurl and OpenSSL on Linux.

Validate the install blocks in fresh R user libraries and new private backend
locations. Exercise the same public setup functions in ordinary R and
RStudio. Record host, R and backend architectures and versions separately.
The backend witness at `scripts/r-release/verify-installed.R` exercises the
public local-bundle path, installed tutorials, exact request previews and
fresh-session reopening. Set `PACKAGE_H_BUNDLE` to the fully verified native
asset and run the `install`, `prepare` and `reopen` phases in separate R sessions
from the same private working directory. It sends no provider requests.
For POSIX installer permission changes, run
`scripts/r-release/verify-posix-install.R` once per R package under each of the
`0002` and `0022` umasks. Use the installed R packages, the same
`PACKAGE_H_BUNDLE` and a fresh per-user backend data location for each run.
Repeat installation with the default connected installer for each authorized
candidate origin. Record qualified platform and R rows before promotion.

Candidate distribution and final public publication are separate approvals.
Use the previously approved seven-case sheet for paid execution by the study
maintainer. Keep the earlier qualified portable procedure available for
historical runs.
