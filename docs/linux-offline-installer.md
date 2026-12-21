# Linux offline backend installation

This is the technical companion to [Install JudgmentLLM for R](install-judgmentllm-for-r.md).

The offline installer needs Linux and a trusted artifact set. For managed runs supply the exact x86-64 standalone CPython 3.12.16 archive and profile listed in the R compatibility records. For historical installs supply a compatible Python 3.11 or newer with `venv` and `ensurepip`. It does not download dependencies. Ask the handoff provider for the manifest and every wheel it lists, including provider dependencies needed for your planned work. Keep them together in one directory. The manifest is a trust input: hashes detect mismatches with it, but do not authenticate an untrusted manifest.

Run the maintainer-supplied script with the full path to the versioned Python executable specified for the bundle. The example uses Python 3.12. Use your bundle's version and paths, and choose a **new** destination whose parent already exists:

```sh
"/path/to/python3.12" "/path/to/bundle/install_linux.py" "/path/to/bundle/manifest.json" "/path/to/new/backend"
```

Before creating the destination, the installer checks each wheel's hash and runs an offline pip dry run in a temporary environment to check compatibility with the selected interpreter and platform. It refuses an existing destination. After preflight, it installs into the new isolated environment, checks dependencies, and checks the installed public console's identity. On failure or interruption it leaves any incomplete destination in place. Inspect it and remove it only if safe, or choose a different destination before retrying. No startup files are changed. In each R session, run the `Sys.setenv` command printed by the installer before calling `rubricLLM::check_setup()` and `pairwiseLLM::check_setup()`. For RStudio, run it inside RStudio too. This selection lasts only for that session. A successful backend install does not guarantee that either R package accepts its particular build or intended route.

## Prepare the managed manifest

Verify the runtime archive against the reviewed R compatibility records before
unpacking it. Include the qualified runtime and exact dependencies for the
study route. Run the installer using that runtime's interpreter. For the managed
manifest, use the fields shown below with `schema_version` set to `2` and add
`managed_runtime_profile_id` from the target platform's compatibility entry.
The installer verifies the wheels and runs the managed identity check against
the installed interpreter and SQLite profile. Record the wheel hash, runtime
archive hash, installed payload and runtime profile with the bundle.

## Historical installation

For a historical workflow use its approved artifacts and compatible interpreter.
The version 1 manifest checks the payload without requiring a managed runtime.
Use UTF-8 JSON and unique keys in each object:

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

List the exact backend wheel and all required dependency wheels with their SHA-256 values. Use wheels only. Supply the independently verified package version and payload digest from the backend's `installed-identity --json` record. Select wheels for the target Python, Linux architecture and C library. The installer reports absent listed wheels before creating the destination. The handoff preparer must include and verify the dependencies for the intended provider extras. `pip check` alone cannot establish that optional provider dependencies were included. Preserve the manifest and artifacts from a trusted handoff. Both R packages must confirm the installed build for the intended workflow before use.
