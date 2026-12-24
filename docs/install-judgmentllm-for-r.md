# Install JudgmentLLM for R

## Set up R or RStudio

Install your R package and its dependencies from your project's package
source using RStudio's **Packages** pane or your usual R installation
command. You can run the package's offline examples immediately.

Before preparing a backend run, check the installation and optionally check
whether your selected provider's credential is present in the R session.

```r
rubricLLM::check_setup(provider = "openai", quiet = FALSE)
pairwiseLLM::check_setup(provider = "openai", quiet = FALSE)
```

Use the line for your package and replace `"openai"` with your provider.
Both packages automatically look for a compatible installed JudgmentLLM.
The check reports what R can find locally. Provider authentication and model
access are checked when you explicitly run the selected provider workflow.

If the check cannot find a usable backend, obtain the compatible setup bundle
for your computer. Open its folder in RStudio and explicitly install the
shared fallback once. Then run `check_setup()` again in your project. The
package check and normal package loading leave your installation unchanged.

```r
source("setup.R")
install_judgmentllm()
```

If setup fails, share `backend-setup.log` with the maintainer. You can keep
using the R packages' offline examples while resolving setup.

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

Use the rubricLLM **Study workflow** vignette for direct scores and the
pairwiseLLM **Provider controls and recovery** vignette for fixed comparisons.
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
