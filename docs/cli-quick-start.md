# Command-line quick start

Run the example with invented writing. The example renders prompts and normalizes synthetic results locally, without an API key. Installing dependencies may download packages. The example itself runs locally.

From a JudgmentLLM repository checkout with Python 3.11 or later and `uv`:

```sh
uv sync --locked --no-dev --extra openai
uv run --offline --no-sync judgmentllm templates list
uv run --offline --no-sync judgmentllm templates preview --config examples/run.yaml --item-id essay_001 --trait organization
uv run --offline --no-sync python examples/offline.py
```

The preview shows how the example rubric and response appear in a prompt. The Python example maps a synthetic probability distribution to a score and prepares repeated comparisons. For a saved mock run, see the [offline lifecycle example](../examples/mock_lifecycle.py). See the [CLI reference](cli-spec.md) for command arguments and the [Python API](python-api.md) for importing the library.

For real data, start with the [provider and model guide](provider-matrix.md) and review the [privacy and recovery guidance](public-execution.md). The command `judgmentllm capabilities --json` describes the installed backend's execution capabilities. The command `judgmentllm auth status --json` checks local credential configuration.
