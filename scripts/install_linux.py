#!/usr/bin/env python3
"""Install a verified local wheel set into a new Linux virtual environment."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def fail(message):
    raise ValueError(message)


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            fail(f"duplicate manifest key: {key!r}")
        fields[key] = value
    return fields


def bootstrap_venv(path, env):
    result = subprocess.run(
        [sys.executable, "-I", "-m", "venv", str(path)],
        check=False,
        env=env,
        capture_output=True,
    )
    if result.returncode:
        fail(
            "Python venv bootstrap failed; install Python 3.11 or newer with venv and ensurepip available"
        )


def install(manifest_path, destination):
    if sys.platform != "linux":
        fail("Linux is required")
    if sys.version_info < (3, 11):  # noqa: UP036 - entry point must explain unsupported Python
        fail("Python 3.11 or newer is required")
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields
    )
    if (
        not isinstance(manifest, dict)
        or set(manifest)
        != {"schema_version", "wheels", "package_version", "package_payload_sha256"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        fail("invalid manifest fields or schema version")
    wheels = manifest["wheels"]
    version = manifest["package_version"]
    payload = manifest["package_payload_sha256"]
    if (
        not isinstance(version, str)
        or not version
        or not isinstance(payload, str)
        or not re.fullmatch(r"[0-9a-f]{64}", payload)
    ):
        fail("invalid expected package identity")
    if not isinstance(wheels, dict) or not wheels:
        fail("manifest must list wheels and their SHA-256 values")
    if (
        sum(
            name.lower().startswith("judgmentllm-")
            for name in wheels
            if isinstance(name, str)
        )
        != 1
    ):
        fail("manifest must include exactly one judgmentllm wheel")
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        fail(f"destination already exists: {dest}; choose a new path")
    if not dest.parent.is_dir():
        fail(f"destination parent does not exist: {dest.parent}")
    # Copy and hash before creating the destination. Pip sees only these copies.
    with tempfile.TemporaryDirectory(prefix="judgmentllm-wheels-") as temporary:
        copies = []
        missing = []
        for name, expected in wheels.items():
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".whl")
                or not isinstance(expected, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected)
            ):
                fail("invalid wheel name or SHA-256 in manifest")
            source = manifest_path.parent / name
            target = Path(temporary) / name
            try:
                src = source.open("rb")
            except FileNotFoundError:
                missing.append(name)
                continue
            with src, target.open("xb") as out:
                digest = hashlib.sha256()
                while chunk := src.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != expected:
                fail(f"wheel verification failed: {name}")
            copies.append(str(target))
        if missing:
            fail(f"missing wheels beside the manifest: {', '.join(sorted(missing))}")
        # Bootstrap and all child processes receive a minimal environment.
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": temporary,
            "PIP_CONFIG_FILE": "/dev/null",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INDEX": "1",
            "PYTHONNOUSERSITE": "1",
        }
        install_args = [
            "-I",
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-cache-dir",
        ]
        # Let pip check its own interpreter, platform and wheel metadata in a disposable venv.
        preflight = Path(temporary) / "preflight"
        bootstrap_venv(preflight, env)
        check = subprocess.run(
            [
                str(preflight / "bin" / "python"),
                *install_args,
                "--dry-run",
                "--ignore-installed",
                *copies,
            ],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
        )
        if check.returncode:
            fail(
                f"wheel compatibility check failed for {sys.executable}: {check.stderr.strip()}"
            )

        dest.mkdir(mode=0o700)
        try:
            bootstrap_venv(dest, env)
            python = dest / "bin" / "python"
            console = dest / "bin" / "judgmentllm"
            subprocess.run(
                [str(python), *install_args, *copies],
                check=True,
                env=env,
            )
            subprocess.run(
                [str(python), "-I", "-m", "pip", "check"], check=True, env=env
            )
            try:
                result = subprocess.run(
                    [str(console), "installed-identity", "--json"],
                    check=False,
                    env=env,
                    capture_output=True,
                    text=True,
                )
            except (OSError, UnicodeError):
                fail("installed console could not be run or returned invalid output")
            if result.returncode:
                fail(
                    f"installed console identity check failed (exit {result.returncode}); check the artifact set"
                )
            try:
                identity = json.loads(result.stdout)
            except (ValueError, TypeError):
                fail("installed console returned invalid identity JSON")
            if not isinstance(identity, dict) or not isinstance(
                identity.get("data"), dict
            ):
                fail("installed console returned invalid identity JSON shape")
            data = identity["data"]
            if (
                identity.get("command") != "installed-identity"
                or identity.get("status") != "ok"
                or data.get("package_version") != version
                or data.get("package_payload_sha256") != payload
            ):
                fail("installed console identity does not match the manifest")
        except Exception as exc:
            # Never delete by pathname: it may no longer refer to our directory.
            raise ValueError(
                f"{exc}. Installation is incomplete; inspect {dest} and remove it only if safe, or choose a new destination"
            ) from exc
    print(f"Installed and verified: {console}")
    print("In the R session, select this executable for both packages:")
    print(
        f"Sys.setenv(RUBRICLLM_BACKEND = {json.dumps(str(console))}, PAIRWISELLM_BACKEND = {json.dumps(str(console))})"
    )
    print("Then run rubricLLM::check_setup() and pairwiseLLM::check_setup().")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", help="path to the trusted local verification manifest"
    )
    parser.add_argument("destination", help="new directory for the isolated backend")
    args = parser.parse_args()
    try:
        install(args.manifest, args.destination)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        print(f"Installation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
