# Install JudgmentLLM for R and RStudio

Use R 4.4 or later and install the compatible release of [rubricLLM](https://github.com/shmercer/rubricLLM) for scoring, [pairwiseLLM](https://github.com/shmercer/pairwiseLLM) for comparisons, or both.

**Release-candidate placeholder.** The coordinated R package versions, download commands, and platform list will be supplied with the release. Until then, use a compatible R package build and a matching backend asset supplied by your maintainer. The current development manifests specify a Linux x86-64 asset. Windows, macOS and other architectures need their own compatible published or supplied asset. The existing pairwiseLLM v1.6.0 workflows have their own [installation and documentation](https://shmercer.github.io/pairwiseLLM/) and can be used independently.

## Install the shared backend once

After installing the matching R package, run one of these commands in R. The installer selects the asset for your computer from the R package's release manifest. The asset includes its own Python runtime.

```r
rubricLLM::install_backend()
# Or, if you installed pairwiseLLM:
# pairwiseLLM::install_backend()
```

For a compatible asset you already have, pass its location. Replace the example filename with the actual file.

```r
rubricLLM::install_backend(bundle = "path/to/compatible-backend.zip")
```

The default installation is per user. When you update the R package, restart R and run the installer again to refresh backend discovery. Keep compatible earlier installations if you still need to open runs they created.

## Check your setup locally

```r
rubricLLM::check_setup(provider = "openai")
# Or:
# pairwiseLLM::check_setup(provider = "openai")
```

Use `details = TRUE` to see which installation R selects. Setup checks run locally. Credential presence means R can find a key. Authentication, billing, and access to your chosen model are checked by the provider.

To configure an API key for a later run, use `file.edit("~/.Renviron")` in R, add the variable for your [provider](provider-matrix.md), then restart R. Keep that file private and out of version control. For a missing backend, check that the asset matches your R package and system, then rerun the installer. If setup continues to select an older backend, check whether your session explicitly selects an executable.

Try [rubricLLM's example](https://github.com/shmercer/rubricLLM/blob/main/vignettes/getting-started.Rmd) or [pairwiseLLM's example](https://github.com/shmercer/pairwiseLLM/blob/master/vignettes/researcher-comparison.Rmd) with synthetic responses. See [developer distribution and older installations](developer-guide.md#distribution-and-compatibility) for maintainer guidance.
