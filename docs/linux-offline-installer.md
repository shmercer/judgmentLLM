# Linux offline backend installation

This is the technical companion to [Install JudgmentLLM for R](install-judgmentllm-for-r.md).

This interim installer needs Linux, Python 3.11 or newer with `venv` and `pip`/`ensurepip` available, and an independently prepared, trusted artifact set. It does not download dependencies. Ask the handoff provider for the manifest and every wheel it lists, including provider dependencies needed for your planned work. Keep them together in one directory. The manifest is a trust input: hashes detect mismatches with it, but do not authenticate an untrusted manifest.

Run the maintainer-supplied script with the full path to the versioned Python executable specified for the bundle. The example uses Python 3.12. Use your bundle's version and paths, and choose a **new** destination whose parent already exists:

```sh
"/path/to/python3.12" "/path/to/bundle/install_linux.py" "/path/to/bundle/manifest.json" "/path/to/new/backend"
```

Before creating the destination, the installer checks each wheel's hash and runs an offline pip dry run in a temporary environment to check compatibility with the selected interpreter and platform. It refuses an existing destination. After preflight, it installs into the new isolated environment, checks dependencies, and checks the installed public console's identity. On failure or interruption it leaves any incomplete destination in place. Inspect it and remove it only if safe, or choose a different destination before retrying. No startup files are changed. In each R session, run the `Sys.setenv` command printed by the installer before calling `rubricLLM::check_setup()` and `pairwiseLLM::check_setup()`. For RStudio, run it inside RStudio too. This selection lasts only for that session. A successful backend install does not guarantee that either R package accepts its particular build or intended route.

For the person preparing the artifact set, `manifest.json` uses UTF-8 JSON. Use the integer `1` for `schema_version` and unique keys in every object. Replace the example values with verified identities:

```json
{
  "schema_version": 1,
  "package_version": "0.1.0a3",
  "package_payload_sha256": "<64 lowercase hexadecimal characters>",
  "wheels": {
    "judgmentllm-0.1.0a3-py3-none-any.whl": "<64 lowercase hexadecimal characters>",
    "dependency-1.0-py3-none-any.whl": "<64 lowercase hexadecimal characters>"
  }
}
```

List the exact backend wheel and all required dependency wheels with their SHA-256 values. Use wheels only. Supply the independently verified package version and payload digest from the backend's `installed-identity --json` record. Select wheels for the target Python, Linux architecture and C library. The installer reports absent listed wheels before creating the destination. The handoff preparer must include and verify the dependencies for the intended provider extras. `pip check` alone cannot establish that optional provider dependencies were included. Preserve the manifest and artifacts from a trusted handoff. This interim mechanism does not establish a final release or R compatibility freeze.
