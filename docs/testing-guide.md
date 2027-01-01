# Testing JudgmentLLM

Install the locked development environment with Python 3.11 on Pop!_OS.

```bash
uv sync --locked --all-extras --group dev --python 3.11
uv run --offline --no-sync pytest -q tests/test_models.py
uv run --offline --no-sync pytest -n 4 --dist worksteal -m 'not serial and not resource and not r_interop'
uv run --offline --no-sync pytest -n 0 -m 'serial and not resource and not r_interop'
```

The focused commands use ordinary discovery and no coverage by default. Use
`-k`, a test path, or `-m smoke` for narrower feedback. Use fewer workers when
local CPU or memory is constrained. Avoid overlapping full local test runs.

| Marker | Purpose |
| --- | --- |
| `serial` | A single pytest process is needed, including cold SDK and exclusive process tests. |
| `resource` | Resource measurements require an isolated lane without pytest workers or coverage. |
| `r_interop` | The test invokes actual R and requires Rscript/jsonlite. |
| `smoke` | Short essential tests for development feedback. |

After cutover, hosted Standard verification supplies the full Standard result
for ordinary PRs. The local Standard command is optional for reproducing or
troubleshooting that result.

```bash
uv run --offline --no-sync python ci/verify.py standard
```

The runner uses a fresh temporary coverage dataset per run. The ordinary
partition measures branches and the serial partition appends to that dataset.
Coverage is reported once and the combined 85% floor applies. Hosted Standard
collects an additional dataset from the managed tests on the qualified Linux
runtime. To reproduce that dataset from the qualified runtime's development
environment, run `python ci/verify.py managed --coverage-file <output-dataset>`.
To reproduce a hosted ordinary partition, run `python ci/verify.py ordinary
--shard 1 --shard-count 6 --coverage-file <output-dataset>`. For a hosted serial
partition, run `python ci/verify.py serial --serial-group study-lifecycle
--coverage-file <output-dataset>` or select `other`.
The `managed-coverage` command still augments an existing serial dataset for
local comparisons. Add `--case-timings <directory>` to retain JUnit timings and
print the slowest setup and test operations. A failed test returns a failing
exit status before the final report.

## Verify affected contracts

- Use existing deterministic fixtures through the public entry point. Keep SDK
  probes, native children and durable state checks real where the boundary
  requires them. Provider transports and credentials stay synthetic.
- Verify actual R consumption of generated exports when changing affected
  cross-language contracts. Check IDs, ordering, attempts, probabilities,
  missingness and provenance. With Rscript and jsonlite installed, run
  `uv run --offline --no-sync python ci/verify.py r`. The lane uses the source
  checkout for test fixtures and a separate non-editable wheel for console
  checks that require installed metadata. Set `JUDGMENTLLM_R_CONSOLE_PYTHON`
  to the Python executable in an existing wheel installation with the locked
  test dependencies to verify an exact artifact. Missing dependencies or failed
  assertions fail the lane.
  If jsonlite is in a personal R library, set `R_LIBS_USER` to that library
  before running the command. The test processes use a temporary home.
- Run the managed installed R workflow in each R repository for changes that
  affect public generative execution. The shared `ci/managed-r` action rebuilds
  the exact pinned backend, installs the R candidate and blocks IP sockets
  during the witnesses. The generative phases use the installed provider SDKs
  and synthetic replies to verify exact preview bytes, physical concurrency,
  recovery and reopening in fresh R sessions. Set `require-public-generative`
  on the coordinated Package G workflows with the final common backend pin and
  `sdk-set` set to `study-batch`. Older pins that lack the generative protocol
  still exercise their existing Batch and Decisions witnesses.
  Set `require-batch-scheduling` on the coordinated capacity-scheduling pin.
  The researcher release lane takes the wheel build epoch from the
  compatibility record keyed by the verified producer. Older managed lanes use
  the producer's commit timestamp.
  These synthetic phases verify three independently keyed jobs per provider,
  remote acceptance before earlier jobs finish, collect-only calls, and
  advancement after an explicit Anthropic processing allowance is freed.
  Use the separate `--batch-study-scale` runner option with `openai`,
  `anthropic` or `gemini` for 10,001 physical requests under the default
  envelopes. It reports the physical and byte allocation, timing, peak
  child RSS and synthetic HTTP overlap.
- On the affected native OS, run the relevant pytest modules. For the full
  native Python run without coverage, use
  `uv run --offline --no-sync python ci/verify.py python --workers 2`.
  To reproduce an individual Extended CI partition, use `python-ordinary
  --workers 2 --shard 1`, `python-ordinary --workers 2 --shard 2` or
  `python-serial` in place of `python --workers 2`.
  Use a short temporary root on Windows for the deep case-directory paths.
  For Windows R backend discovery, run `scripts/r-release/verify-installed.R`
  with argument `windows-launch-chain` from a private directory with both R
  packages installed. It exercises the real PowerShell verifier on inert
  files, with an interpreter home inside and outside the managed generation.
- Run changed resource tests with `-n 0 -m resource` in an isolated environment
  with the safeguards in [local verification](local-ci.md). Use the
  `ci/verify.py resources` lane for the full resource suite.
- For packaging changes, use the distribution audit in
  `tests/test_distribution_manifest.py` and the build/install commands in the
  [README](../README.md). Preserve the installed package boundary and existing
  security/data-integrity tests.

See the [verification policy](ci-optimization.md) for PR, weekly and release
checks.

### Managed installed R witness shards

The managed R action accepts a `shard` input for the complete current workflow:
`base`, `openai`, `anthropic`, `gemini` or `generative`. The default `all`
runs the complete plan in one local invocation. Each hosted shard independently
builds the same pinned backend, installs the same R candidate and uses its own
private managed storage and offline fixtures. The base shard covers Decisions
and Messages lifecycle, plus Luna Choice for pairwiseLLM; provider shards keep
all corresponding scheduling, shutdown and cancellation episodes (including the
Anthropic limited-capacity and OpenAI/Anthropic uncertain-stop cases) and native
Batch retry tests (including automatic Gemini). The generative shard retains
all live and bulk-live cases. Phases of a saved original remain sequential.

The R workflow retains the existing `Linux managed installed backend` check as
an aggregate of five successful jobs. Each successful shard writes a receipt
listing the completed witness families and exact R source and backend commit;
the aggregate checks them against the full expected plan, exact candidate and
backend pin. No missing, duplicate, skipped or cancelled shard satisfies the
aggregate. Separate logs and installed identity artifacts are retained with a
shard suffix. The `all` invocation is available for reproduction, and explicit
study-scale or ordinary-compatibility standalone work remains unchanged.
