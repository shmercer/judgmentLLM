# macOS offline backend installation

For the researcher walkthrough, see [Install JudgmentLLM for R](install-judgmentllm-for-r.md#install-on-macos). Native macOS installation and discovery in both R packages still need release verification.

Ship `install_macos.py` and its same-revision companion `install_linux.py` with the trusted manifest and every wheel it lists. Use the shared [manifest format and verification rules](linux-offline-installer.md). Record the macOS version, Python version and interpreter architecture for the bundle, and supply the full path to an installed Python 3.11 or later with `venv` and `ensurepip` available. Include the dependencies for the intended provider extras and independently verify the backend version and normalized payload SHA-256. Prepare and qualify each combination you intend to offer.

Pip checks the verified wheel copies against the selected interpreter in a temporary environment before the installer creates the destination. If compatibility fails, use the interpreter specified for the bundle or supply a matching bundle. After preflight, the installer checks dependencies and invokes the new environment's `bin/judgmentllm` to verify its identity. An incomplete destination is left for inspection. The printed R command selects the executable for the current R session.

On an approved native runner, exercise `python -m pytest -q tests/test_install_linux.py` with the target interpreter. Then install the reviewed bundle using the researcher walkthrough, including paths with spaces. In fresh R and RStudio sessions, use the printed selection and record the normalized executable and payload identity from both public setup checks. Verify the intended offline workflows with the reviewed R builds.
