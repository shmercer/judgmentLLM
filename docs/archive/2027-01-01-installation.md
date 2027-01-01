> Historical reference. See the [current documentation](../../README.md) for ordinary use.

# Install JudgmentLLM for R

## Install the R packages and shared backend

For JudgmentLLM 0.1.0a4, use rubricLLM 0.0.0.9001 and pairwiseLLM 1.6.0.9001.
When the [JudgmentLLM 0.1.0a4 release](https://github.com/shmercer/judgmentLLM/releases/tag/v0.1.0a4)
is available, follow its installation commands in R or RStudio. The release
lists the supported operating systems, architectures and R versions, with
checksums for each download.

On Linux x64 with glibc, use the pinned source commands in the release.
For another R or OS combination, use the source route only when native
R, its dependencies and the matching backend kit are compatible with
your setup. Both R packages require R 4.4 or newer. Source installation
can require a compiler toolchain and system libraries. The shared backend
includes its own runtime.

```r
rubricLLM::install_backend()
scoring <- rubricLLM::check_setup()
comparison <- pairwiseLLM::check_setup()
stopifnot(identical(scoring$backend$kit, "current"),
          identical(comparison$backend$kit, "current"),
          scoring$build$status == "verified", comparison$build$status == "verified")
```

Both checks should show a verified build and the current launcher. If you
selected an older executable for a saved study, clear that selection before
starting a new managed run. Keep the older installation for existing studies.

After updating the R packages, run `install_backend()` even if the backend
version looks unchanged. This refreshes the launcher when needed so you can
switch between R and the command line without losing automatic discovery.
Keep earlier installations for saved runs. Leave the installed files alone
if verification fails and run the installer again.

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
original backend, follow the instructions for that version to select it
explicitly. The installer leaves earlier installations and saved runs in place.

To configure a key, open `file.edit("~/.Renviron")` and add only the relevant
variable, such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.
Keep that file private, finish editing, and restart R. Skip the edit if the
key is already present. The check reports key presence only. Network
reachability, account authentication, and access to a model are separate.
Routine install and setup send no provider requests. Use `details = TRUE`
for the selected installation path and runtime evidence when troubleshooting.

Use the installed tutorials to design and preview a first assessment. Check the
version-specific storage instructions below before preparing a run.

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

Start with the installed offline example and invented inputs. With a matched
build that supports project references, choose a writable project folder as you
normally would. JudgmentLLM saves the assessment and execution record privately
on the same computer and puts a reference in the project. Keep that reference
and use the original run when checking status or continuing. Export results
deliberately when moving or sharing an analysis.

The [JudgmentLLM 0.1.0a3 release](https://github.com/shmercer/judgmentLLM/releases/tag/package-h-study-1)
uses a direct run store. With that distribution, select a private run path with
trusted parents on local ext4, APFS, or fixed NTFS, as applicable. Reopen
earlier runs with their original compatible backend and store. Both R packages
can find an installed 0.1.0a3 backend for saved runs and an installed 0.1.0a4
backend for new runs. [Run storage and recovery](../project-run-storage.md)

Open your study folder in RStudio and run these lines with that folder as the
working directory. The scripts are included in the installed packages, including
when installing from GitHub without building vignettes.

```r
open_lesson <- function(package, lesson,
                        destination = paste0(lesson, "-", packageVersion(package), ".R")) {
  example <- system.file("examples", paste0(lesson, ".R"),
                         package = package, mustWork = TRUE)
  if (file.exists(destination)) {
    stop("An editable copy already exists. Choose a different destination filename.",
         call. = FALSE)
  }
  if (!file.copy(example, destination, overwrite = FALSE)) {
    stop("Could not copy the lesson. Check that you can write to the study folder.",
         call. = FALSE)
  }
  file.edit(destination)
}

open_lesson("rubricLLM", "researcher-scoring")
# For the comparative lesson, run open_lesson("pairwiseLLM", "researcher-comparison").
```

Start with the invented responses in your editable copy. The filename includes
the installed R package version so you can keep your earlier edits beside the
new lesson. To make a second copy of the same version, pass a fresh filename
such as `destination = "scoring-second-copy.R"`. The package's researcher vignette is
supplementary reading when the installed build includes vignettes. Select a
named study folder for your original runs and cut index.
An explicit execution or submission command uses your configured account and
may incur charges. Apply your study's data permissions before sending data to
a provider.

## Bundle preparation and historical installation

Managed compatibility currently covers qualified native x86-64 glibc Linux
and Apple Silicon profiles with bounded CPython and SQLite versions on
supported local filesystems. The exact qualified fallback remains available.
See the [runtime contract](../managed-authority.md#store-and-runtime) for maintainer
runtime compatibility and update requirements.

The bundle root includes [setup.R](../study-handoff/setup.R), the RStudio project,
and the two editable workflow scripts. Supply a platform/R-specific prepared
`r-library/`, `r-version.txt` with the exact target R version, and
`backend/` with the reviewed installer scripts, manifest, wheels, and the
qualified unpacked runtime under `backend/python/`. Keep digests and the
build recipe in the technical manifest. Verify the libraries load from a
fresh RStudio session. Keep that install and diagnostic evidence alongside
the [independent observer records](../study-handoff/observer.md).

Maintainers can use the [Linux](../linux-offline-installer.md),
[Intel macOS](../macos-offline-installer.md), or
[Windows](../windows-offline-installer.md) instructions to prepare and verify a
bundle. Those guides describe the interpreter, manifests and wheel sets and
explain the historical installation format. See [R interoperability](../r-interoperability.md#shared-setup-for-r-and-rstudio)
for diagnostic and credential setup details.
