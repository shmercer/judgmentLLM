# Install JudgmentLLM for R

**Preview.** The user-run installer is Linux-only and requires a complete reviewed offline bundle. Clean installation for the coordinated study builds is still awaiting verification. The installer is unsupported on macOS and Windows. If you use either platform, ask your study maintainer whether a compatible backend and platform-specific instructions are available.

## Get the builds for your study

Ask your study maintainer for the reviewed `rubricLLM` and `pairwiseLLM` builds, their R dependencies, and the matching JudgmentLLM backend for your workflow. The two R packages share one backend. For the Linux preview, ask for the installer script, its manifest and every wheel listed in it. Keep the manifest and wheels together. Use the Python version and architecture specified with the bundle.

## Install on Linux

Install the two reviewed R packages in your project using the maintainer's instructions. Open a terminal and use the path to the versioned Python executable specified for your bundle. The example uses Python 3.12. Use the exact version for your bundle with `venv` and `ensurepip` available. Replace the example paths with the paths to that executable, the supplied script, and the manifest. Choose a new backend directory under an existing parent you can write to.

```sh
"/path/to/python3.12" "/path/to/bundle/install_linux.py" "/path/to/bundle/manifest.json" "$HOME/judgmentllm-study-backend"
```

If the installer lists missing wheels, send the filenames to the maintainer and wait for the complete bundle. If it reports an incompatible wheel, check the supplied Python version and architecture before retrying. If installation leaves an incomplete directory, choose a fresh destination when you retry.

## Check both packages in R or RStudio

Open a fresh session in the project you will use. Paste the `Sys.setenv(...)` line printed by the installer, then run both checks:

```r
rubricLLM::check_setup(quiet = FALSE)
pairwiseLLM::check_setup(quiet = FALSE)
```

Confirm that both checks find the same executable and recognize the build. If either check reports a problem, share the setup message with your study maintainer. Repeat the selection and checks in each fresh R or RStudio session where you plan to work. The setup checks are local. Confirm with your maintainer that the build is approved for your specific study workflow before using it with study data.

For credential checks and setup diagnostics, see [R interoperability](r-interoperability.md#shared-setup-for-r-and-rstudio). For bundle preparation, see [Linux offline backend installation](linux-offline-installer.md).
