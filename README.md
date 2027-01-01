# JudgmentLLM

JudgmentLLM runs two kinds of text assessment. Use [rubricLLM](https://github.com/shmercer/rubricLLM) to score each response against ordered rubric levels, or [pairwiseLLM](https://github.com/shmercer/pairwiseLLM) to compare two responses on a criterion and analyze the resulting comparisons in R. Both packages can use one shared JudgmentLLM installation.

Start with invented responses and preview the questions before sending any text. JudgmentLLM saves runs so you can check progress, reopen partial results, and continue from the original run.

## Start in R or RStudio

- [Install JudgmentLLM for R](docs/install-judgmentllm-for-r.md)
- [Choose a provider and model](docs/provider-matrix.md)
- [Preview, run, and recover an assessment](docs/public-execution.md)
- [Use native Score and Choice](docs/decisions-guide.md)

## Use JudgmentLLM from Python or the command line

Try the [offline command-line example](docs/cli-quick-start.md). The [CLI reference](docs/cli-spec.md) and [Python API](docs/python-api.md) describe configuration and saved-run interfaces.

## Develop and maintain JudgmentLLM

See the [developer documentation](docs/developer-guide.md) for architecture, adapter specifications, build instructions, compatibility records, and verification evidence.
