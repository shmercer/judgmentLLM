# Windows offline backend installation

This is the technical companion to [Install JudgmentLLM for R](install-judgmentllm-for-r.md). Installed managed execution, recovery and reopening were verified on standard-user x86-64 Windows with local NTFS.

Ship `install_windows.py` and its same-revision companion `install_linux.py` together with the trusted manifest and the exact wheel set. The Windows entry point uses the same [manifest format and verification rules](linux-offline-installer.md) as Linux. Select wheels for the bundle's Windows architecture and Python version. Include dependencies for the intended provider extras and independently verify the backend version and normalized payload SHA-256. For managed runs supply the approved Windows x86-64 standalone runtime archive. For a historical bundle supply a compatible Python 3.11 or newer with `venv` and `ensurepip`. Use its actual `python.exe` so a launcher or Store alias cannot install or select a different interpreter.

The installer runs an offline compatibility check in a disposable virtual environment before creating the requested destination. It installs the verified copies, checks dependencies, and invokes only the new environment's `Scripts\judgmentllm.exe` to verify the console's installed identity. The line printed for R selects that executable for the current session. An incomplete destination is left for inspection.

On an authorized Windows runner, run `python -m pytest -q tests/test_install_linux.py` from the checkout. For release verification, use the approved bundle in a fresh Windows R or RStudio session and record the normalized executable and payload identity reported by both public setup checks, plus intended-route compatibility.
