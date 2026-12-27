# Install JudgmentLLM for R

## Install the coordinated study packages

In an ordinary R or RStudio session, use the qualified distribution
inventory's installation commands for your R version and architecture.
The maintainer guide shows the provisional command template. A candidate
asset is available for installation only when listed by the coordinated R
build. Setup reports the R and host architecture and asset availability
separately from the installed backend and its verified runtime. Use the paired native R binaries on
Windows and macOS when listed. First install the required R dependencies with
the release's `pak` command, then pass the two versioned binary URLs to
`install.packages(..., repos = NULL, type = .Platform$pkgType)`. On Linux or
when the release lacks an applicable binary, use the two exact GitHub commits
from the release notes. Install `remotes` once if needed, then substitute
the coordinated commits shown in those notes.

```r
install.packages("remotes")
remotes::install_github("shmercer/rubricLLM@<full-commit>", dependencies = NA, upgrade = "never")
remotes::install_github("shmercer/pairwiseLLM@<full-commit>", dependencies = NA, upgrade = "never")
```

Both R packages require R 4.4 or newer. Source installs can require an R
compiler toolchain and system libraries. The shared backend comes with its
own runtime.

```r
rubricLLM::install_backend()
rubricLLM::check_setup(provider = "openai")
pairwiseLLM::check_setup(provider = "openai")
```

Call `install_backend()` once from either package. It installs in your
per-user data directory and automatically uses the compatible asset for your
native platform. If setup reports a missing or damaged installation, run the
installer again. It leaves older complete installs available for saved runs.
When updating a study, install both coordinated R package versions, restart R,
then run the backend installer and the two checks again. For a verified local
asset, pass its filename as `bundle` to `install_backend()`. On Linux and
macOS, automatic discovery verifies the bundled launch files before running
the backend. If a previous managed installation has no launch seal, install
the coordinated backend again. For an earlier study that needs its exact
original backend, follow the qualified historical instructions to select it
explicitly. The installer leaves earlier installations and saved runs in place.

To configure a key, open `file.edit("~/.Renviron")` and add only the relevant
variable, such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.
Keep that file private, finish editing, and restart R. Skip the edit if the
key is already present. The check reports key presence only. Network
reachability, account authentication, and access to a model are separate.
Routine install and setup send no provider requests. Use `details = TRUE`
for the selected installation path and runtime evidence when troubleshooting.

Use the maintained researcher tutorials to design and preview a first
assessment. If the default run directory is unsuitable for managed work,
supply a private location on the qualified local filesystem described below.

### Open a prepared study bundle

For a bundle that includes a prepared R library, you can also keep the
backend inside that specific project.

1. Ask the study maintainer for the private bundle for your computer and R
   version. Extract it to a writable folder on the supported local disk. Open
   its project in RStudio.
2. Run the first two lines below once. They install the reviewed backend from the
   bundle. The prepared R library is already in the project folder.
3. Restart RStudio, source the setup file again, and open the study with its
   project-local backend.

```r
source("setup.R")
install_study_backend()

# In the fresh RStudio session:
source("setup.R")
open_study(use_bundled_backend = TRUE)
```

If setup still fails, share the setup diagnostic file with the maintainer.
Copy the installed direct or comparative example to an editable file in the
project, and follow the steps in that example.

## Try a local study

Start with the package's installed offline example and invented inputs. Use a
private folder on local ext4 with barriers (Linux), local APFS (macOS), or a
fixed local NTFS volume (Windows) for the active run. You can keep your RStudio
project and inputs elsewhere. Keep the original run reference and directory
for status and continuation. Save the result receipt or reference with its
detached export so you can open the same result in fresh R without credentials.

Open your study folder in RStudio and run these lines with that folder as the
working directory. The scripts are included in the installed packages, including
when installing from GitHub without building vignettes.

```r
scoring_example <- system.file("examples", "researcher-scoring.R",
                               package = "rubricLLM", mustWork = TRUE)
comparison_example <- system.file("examples", "researcher-comparison.R",
                                  package = "pairwiseLLM", mustWork = TRUE)
file.copy(c(scoring_example, comparison_example), to = getwd(), overwrite = FALSE)
file.edit("researcher-scoring.R")
# For the comparative lesson, use file.edit("researcher-comparison.R").
```

Start with the invented responses in your editable copy. The copy command
preserves files you have already edited. The package's researcher vignette is
supplementary reading when the installed build includes vignettes. Select a
named study folder for your original runs and cut index.
An explicit execution or submission command uses your configured account and
may incur charges. Apply your study's data permissions before sending data to
a provider.

## Bundle preparation and historical installation

Managed compatibility currently covers qualified native x86-64 glibc Linux
and Apple Silicon profiles with bounded CPython and SQLite versions on
supported local filesystems. The exact qualified fallback remains available.
See the [runtime contract](managed-authority.md#store-and-runtime) for maintainer
qualification and update requirements.

The bundle root includes [setup.R](study-handoff/setup.R), the RStudio project,
and the two editable workflow scripts. Supply a platform/R-specific prepared
`r-library/`, `r-version.txt` with the exact target R version, and
`backend/` with the reviewed installer scripts, manifest, wheels, and the
qualified unpacked runtime under `backend/python/`. Keep digests and the
build recipe in the technical manifest. Verify the libraries load from a
fresh RStudio session. Keep that install and diagnostic evidence alongside
the [independent observer records](study-handoff/observer.md).

Maintainers can use the [Linux](linux-offline-installer.md),
[Intel macOS](macos-offline-installer.md), or
[Windows](windows-offline-installer.md) instructions to prepare and verify a
bundle. Those guides describe the interpreter, manifests and wheel sets and
explain the historical installation format. See [R interoperability](r-interoperability.md#shared-setup-for-r-and-rstudio)
for diagnostic and credential setup details.
