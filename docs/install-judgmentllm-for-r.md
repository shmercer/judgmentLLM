# Install JudgmentLLM for R

## Set up your study in RStudio

1. Ask the study maintainer for the reviewed parts for your computer: the two R
   packages and their dependencies, plus one matching JudgmentLLM offline bundle.
   The current managed builds were verified on x86-64 Linux, Intel macOS, and
   standard-user x86-64 Windows. Use the bundle supplied for your platform. A
   public download or one-click installer for all three platforms is pending. Use the reviewed bundle supplied by the maintainer.
2. Install the supplied R packages in the library for your project. Keep the
   backend bundle together and run the platform install command supplied with
   it. Use the interpreter included with or named by that bundle. The installer
   creates its own isolated directory and verifies the installed backend and
   runtime. Pick a new directory under an existing folder you can write to.
3. Restart R or RStudio. If the backend is already on your PATH, run the setup
   checks below. Otherwise paste the `Sys.setenv(...)` line printed by the
   installer. The line selects the same executable for both R packages in that
   session.

```r
rubricLLM::check_setup(quiet = FALSE)
pairwiseLLM::check_setup(quiet = FALSE)
rubricLLM::rubricllm_backend(managed = TRUE)
pairwiseLLM::pairwisellm_backend(managed = TRUE)
```

Both setup checks should identify the same reviewed executable. The two
managed selectors verify that it can open new managed runs for each package.
Run the checks again after restarting your session or changing the installed
bundle. If a file is missing or a check fails, send its setup message to the
maintainer and ask for the matching bundle. If the installer left an incomplete
directory, choose a fresh destination when you retry.

## Try a local study

Start with the package's installed offline example and invented inputs. Use a
private folder on local ext4 with barriers (Linux), APFS (Intel macOS), or a
fixed local NTFS volume (Windows) for the active run. You can keep your RStudio
project and inputs elsewhere. Keep the original run reference and directory
for status and continuation. Save the result receipt or reference with its
detached export so you can open the same result in fresh R without credentials.

Use the rubricLLM **Live and bulk scoring** vignette for direct scores and the
pairwiseLLM **Provider controls and recovery** vignette for fixed comparisons.
Separate provider and study approval is required before submitting real work.

## Bundle preparation and historical installation

Maintainers can use the [Linux](linux-offline-installer.md),
[Intel macOS](macos-offline-installer.md), or
[Windows](windows-offline-installer.md) instructions to prepare and verify a
bundle. Those guides describe the interpreter, manifests and wheel sets and
explain the historical installation format. See [R interoperability](r-interoperability.md#shared-setup-for-r-and-rstudio)
for diagnostic and credential setup details.
