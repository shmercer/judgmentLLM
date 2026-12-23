# Install JudgmentLLM for R

## Set up your study in RStudio

Both R packages can use the same reviewed JudgmentLLM install when it is
available on PATH and passes their setup check. Run `check_setup()` first.
On Linux, the supported compatible install uses native x86-64 glibc,
CPython 3.12.15 or a later 3.12 patch, and SQLite 3.53.1 or a later 3.53
patch. Use the maintainer's reviewed backend wheel and ordinary provider
extras in a local virtual environment. Put its bin directory on PATH before
starting RStudio. The packages check compatibility themselves.

Use the private exact fallback bundle below if there is no compatible
installation or it cannot be found.

1. Ask the study maintainer for the private bundle for your computer and R
   version. Extract it to a writable folder on the supported local disk. Open
   its project in RStudio.
2. Run the first two lines below once. They install the reviewed backend from the
   bundle. The prepared R library is already in the project folder.
3. Restart RStudio, source the setup file again, and open the study. The two
   packages should verify the same backend in this session. If discovery
   fails, restart and use the documented selection from this bundle.

```r
source("setup.R")
install_study_backend()

# In the fresh RStudio session:
source("setup.R")
open_study()

# Use this instead if normal discovery cannot find the bundled backend:
# open_study(use_bundled_backend = TRUE)
```

If setup still fails, share the setup diagnostic file with the maintainer.
Copy the installed direct or comparative example to an editable file in the
project, and follow the steps in that example.

## Try a local study

Start with the package's installed offline example and invented inputs. Use a
private folder on local ext4 with barriers (Linux), APFS (Intel macOS), or a
fixed local NTFS volume (Windows) for the active run. You can keep your RStudio
project and inputs elsewhere. Keep the original run reference and directory
for status and continuation. Save the result receipt or reference with its
detached export so you can open the same result in fresh R without credentials.

Use the rubricLLM **Study workflow** vignette for direct scores and the
pairwiseLLM **Provider controls and recovery** vignette for fixed comparisons.
Separate provider and study approval is required before submitting real work.

## Bundle preparation and historical installation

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
