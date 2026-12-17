# Install JudgmentLLM for R

**Preview.** The Linux, macOS and Windows installers require a reviewed offline bundle. Native macOS and Windows installation and R setup are still awaiting verification. Clean installation for the coordinated study builds is still awaiting verification.

## Get the builds for your study

Ask your study maintainer for the reviewed `rubricLLM` and `pairwiseLLM` builds, their R dependencies, and the matching JudgmentLLM backend for your workflow. The two R packages share one backend. Ask for the complete offline bundle for your platform and keep its files together. Use the Python version and architecture specified with the bundle.

## Install on Linux

Install the two reviewed R packages in your project using the maintainer's instructions. Open a terminal and use the path to the versioned Python executable specified for your bundle. The example uses Python 3.12. Use the exact version for your bundle with `venv` and `ensurepip` available. Replace the example paths with the paths to that executable, the supplied script, and the manifest. Choose a new backend directory under an existing parent you can write to.

```sh
"/path/to/python3.12" "/path/to/bundle/install_linux.py" "/path/to/bundle/manifest.json" "$HOME/judgmentllm-study-backend"
```

If the installer lists missing wheels, send the filenames to the maintainer and wait for the complete bundle. If it reports an incompatible wheel, check the supplied Python version and architecture before retrying. If installation leaves an incomplete directory, choose a fresh destination when you retry.

## Install on macOS

Install the two reviewed R packages using your maintainer's instructions. Open Terminal and use the full path to the Python executable your maintainer specifies for your Mac and bundle. Replace the example paths below. Choose a new backend folder inside an existing folder you can write to.

```sh
"/path/to/python3.12" -I "/path/to/Study Bundle/install_macos.py" "/path/to/Study Bundle/manifest.json" "$HOME/Library/Application Support/JudgmentLLM Study Backend"
```

If Python fails to start, check the path with your maintainer. If a file is missing or incompatible, ask for the complete bundle matched to your Mac and Python. If installation leaves an incomplete folder, choose a fresh destination when you retry.

## Install on Windows

Install the two reviewed R packages in your project using the maintainer's instructions. Open PowerShell and run the supplied installer with the full path to your already-installed Python executable. Use the Python version and architecture specified for the bundle, with `venv` and `ensurepip` available. The example uses Python 3.12. Replace all four paths and choose a new backend folder under an existing folder you can write to.

```powershell
& 'C:\Program Files\Python312\python.exe' -I 'C:\Study Bundle\install_windows.py' 'C:\Study Bundle\manifest.json' 'C:\Study Files\JudgmentLLM Backend'
```

If Python cannot be started, check the path with your maintainer. If the installer reports a missing or incompatible file, ask for the complete bundle matched to your Python. If it reports an incomplete installation, choose a fresh destination when you retry.

## Check both packages in R or RStudio

Open a fresh session in the project you will use. Paste the `Sys.setenv(...)` line printed by the installer, then run both checks:

```r
rubricLLM::check_setup(quiet = FALSE)
pairwiseLLM::check_setup(quiet = FALSE)
```

Confirm that both checks find the executable printed by the installer and recognize the build. If either check reports a problem, share the setup message with your study maintainer. Repeat the selection and checks in each fresh R or RStudio session where you plan to work. The setup checks are local. Confirm with your maintainer that the build is approved for your specific study workflow before using it with study data.

For credential checks and setup diagnostics, see [R interoperability](r-interoperability.md#shared-setup-for-r-and-rstudio). For bundle preparation, see the [Linux](linux-offline-installer.md), [macOS](macos-offline-installer.md) and [Windows](windows-offline-installer.md) technical guides.
