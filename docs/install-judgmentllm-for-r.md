# Install JudgmentLLM for R and RStudio

Use R 4.4 or later. Choose [rubricLLM](https://github.com/shmercer/rubricLLM) for scoring, [pairwiseLLM](https://github.com/shmercer/pairwiseLLM) for comparisons, or both.

## Install the shared backend once

**Release-candidate setup.** If your maintainer supplied a candidate, install
the R package from that distribution and use its matching backend archive.
The R package must list that exact archive for your platform. The development
manifests list Linux x86-64 only. A private candidate for another platform must
include matching R package builds and a backend archive for that platform.

After installing one of the compatible R packages, replace the example path
with the path to the supplied archive. It includes its own Python runtime.

```r
rubricLLM::install_backend(bundle = "path/to/supplied-backend.zip")
# Or, if you installed pairwiseLLM:
# pairwiseLLM::install_backend(bundle = "path/to/supplied-backend.zip")
```

Once the matching release and platform asset are published, run
`rubricLLM::install_backend()` or `pairwiseLLM::install_backend()` to download
the asset listed by your installed R package. If you use both packages, install
the shared backend once. The existing pairwiseLLM v1.6.0 workflows have their
own [installation and documentation](https://shmercer.github.io/pairwiseLLM/).

The default installation is per user. When you update the R package, restart R and run the installer again to refresh backend discovery. Keep compatible earlier installations if you still need to open runs they created.

## Check your setup locally

```r
rubricLLM::check_setup(provider = "openai")
# Or:
# pairwiseLLM::check_setup(provider = "openai")
```

Use `details = TRUE` to see which installation R selects. Setup checks run locally. Credential presence means R can find a key. Authentication, billing, and access to your chosen model are checked by the provider.

To configure an API key for a later run, use `file.edit("~/.Renviron")` in R, add the variable for your [provider](provider-matrix.md), then restart R. Keep that file private and out of version control. For a missing backend, check that the asset matches your R package and system, then rerun the matching installation command above. If setup continues to select an older backend, check whether your session explicitly selects an executable.

Try [rubricLLM's example](https://github.com/shmercer/rubricLLM/blob/main/vignettes/getting-started.Rmd) or [pairwiseLLM's example](https://github.com/shmercer/pairwiseLLM/blob/master/vignettes/researcher-comparison.Rmd) with synthetic responses. See [developer distribution and older installations](developer-guide.md#distribution-and-compatibility) for maintainer guidance.
