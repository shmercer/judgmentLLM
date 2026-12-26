# Build the shared backend for R

The coordinated R packages pin the same `backend-release.json` and include
identical copies of `scripts/r-release/backend-install.R`. Make the backend
wheel from a clean committed checkout. The backend release manifest names
the producer and does not depend on the hashes of R packages that pin it.
Record those package hashes in the coordinated distribution inventory.

Supply the retained standalone runtime and a directory of binary wheels
for each native target. The runtime names and exact fallback hashes are
recorded in `persistence/authority_runtime.py`. Apple Silicon requires a
reviewed archive hash and native qualification of the actual runtime.
Prepare each wheelhouse with the locked OpenAI, Anthropic, Google, and
TypeSafe extras. Include the cache extra when the release advertises it.
Keep the runtime and wheel license notices with the redistributed assets.

```sh
uv build --offline --wheel --out-dir /private/study-release/wheel
uv run --offline --no-sync python scripts/build_r_backend_release.py \
  --wheel /private/study-release/wheel/judgmentllm-0.1.0a3-py3-none-any.whl \
  --output /private/study-release/assets \
  --release-url https://github.com/shmercer/judgmentLLM/releases/download/package-h-study-1 \
  --kit linux-x86_64 /private/runtime.tar.gz /private/linux-wheelhouse
```

Repeat `--kit` for `windows-x86_64`, `macos-x86_64` and `macos-arm64` when
building coordinated candidates. Supply `--macos-arm64-sha256` for the latter.
A partial local build can exercise available native assets. Only advertise
platforms after the ordinary R and RStudio acceptance on those assets.

The archive contains regular files, the existing offline installer and wheel
manifest, and the pinned runtime. The R installer verifies the complete asset
before extracting it, installs using only the supplied wheels, and registers
the installation after the managed identity probe. A local copy of the exact
asset follows the same path through `install_backend(bundle = ...)`.
