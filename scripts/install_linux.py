#!/usr/bin/env python3
"""Install a verified local wheel set into a new Linux virtual environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO, cast

if TYPE_CHECKING:
    from typing import TypeGuard


def fail(message: str) -> NoReturn:
    raise ValueError(message)


def is_json_object(value: object) -> TypeGuard[dict[str, object]]:
    if not isinstance(value, dict):
        return False
    # Treat the keys and values as unvalidated until checked by the caller.
    return all(isinstance(key, str) for key in cast("Mapping[object, object]", value))


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            fail(f"duplicate manifest key: {key!r}")
        fields[key] = value
    return fields


def bootstrap_venv(path: Path, env: Mapping[str, str]) -> None:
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


# Run inside the new venv using the same bundled distlib that pip used to
# generate its native console. A late sys.dont_write_bytecode assignment
# cannot prevent caches created during startup. Keep pip's RECORD accurate.
_MANAGED_LAUNCHER = r"""
import base64
import csv
import hashlib
import os
import sys
from importlib.metadata import distribution
from pathlib import Path
from pip._vendor.distlib.scripts import ScriptMaker

console = Path(sys.argv[1])
dist = distribution("judgmentllm")
entry, = dist.entry_points.select(group="console_scripts", name="judgmentllm")
record, = (f for f in dist.files if f.name == "RECORD" and f.parent.name.endswith(".dist-info"))
with record.locate().open(encoding="utf-8", newline="") as stream:
    rows = list(csv.reader(stream))
row, = (r for r in rows if Path(os.path.abspath(dist.locate_file(r[0]))) == console)

maker = ScriptMaker(None, str(console.parent))
maker.variants = {""}
maker.clobber = True
maker.script_template = (
    'import os, sys\n'
    'if not sys.flags.dont_write_bytecode: raise SystemExit("Expected Python -B")\n'
    'os.environ["PYTHONDONTWRITEBYTECODE"] = "1"\n'
    'from %(module)s import %(import_name)s\n'
    'sys.argv[0] = sys.argv[0].removesuffix(".exe")\n'
    'sys.exit(%(func)s())\n'
)
created, = maker.make(f"judgmentllm = {entry.value}", options={"interpreter_args": ["-B"]})
if Path(created) != console:
    raise SystemExit("Unexpected console path")
data = console.read_bytes()
digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
row[1:] = ["sha256=" + digest, str(len(data))]
with record.locate().open("w", encoding="utf-8", newline="") as stream:
    csv.writer(stream).writerows(rows)
"""


def install(
    manifest_path: str | Path, destination: str | Path, *, platform: str = "linux"
) -> None:
    windows = platform == "win32"
    macos = platform == "darwin"
    if sys.platform != platform:
        if macos:
            fail("macOS is required")
        fail("Windows is required" if windows else "Linux is required")
    scripts = "Scripts" if windows else "bin"
    python_name = "python.exe" if windows else "python"
    console_name = "judgmentllm.exe" if windows else "judgmentllm"
    if sys.version_info < (3, 11):  # noqa: UP036 - entry point must explain unsupported Python
        fail("Python 3.11 or newer is required")
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest: object = json.loads(
        manifest_path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields
    )
    manifest_fields = {
        "schema_version",
        "wheels",
        "package_version",
        "package_payload_sha256",
    }
    if (
        not is_json_object(manifest)
        or type(manifest.get("schema_version")) is not int
        or (manifest.get("schema_version") == 1 and set(manifest) != manifest_fields)
        or (
            manifest.get("schema_version") == 2
            and set(manifest) != manifest_fields | {"managed_runtime_profile_id"}
        )
        or manifest.get("schema_version") not in (1, 2)
    ):
        fail("invalid manifest fields or schema version")
    managed = manifest["schema_version"] == 2
    profile_id = manifest.get("managed_runtime_profile_id")
    if managed and (
        not isinstance(profile_id, str) or not re.fullmatch(r"[0-9a-f]{64}", profile_id)
    ):
        fail("invalid expected managed runtime profile")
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
    if not is_json_object(wheels) or not wheels:
        fail("manifest must list wheels and their SHA-256 values")
    if sum(name.lower().startswith("judgmentllm-") for name in wheels) != 1:
        fail("manifest must include exactly one judgmentllm wheel")
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        fail(f"destination already exists: {dest}; choose a new path")
    if not dest.parent.is_dir():
        fail(f"destination parent does not exist: {dest.parent}")
    # Copy and hash before creating the destination. Pip sees only these copies.
    with tempfile.TemporaryDirectory(prefix="judgmentllm-wheels-") as temporary:
        copies: list[str] = []
        missing: list[str] = []
        for name, expected in wheels.items():
            if (
                Path(name).name != name
                or not name.endswith(".whl")
                # Keep Windows device names, drive paths and NTFS streams out of the copy.
                or (
                    windows
                    and not re.fullmatch(r"[A-Za-z0-9_]+-[A-Za-z0-9_.+-]+\.whl", name)
                )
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
            "HOME": temporary,
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INDEX": "1",
            "PYTHONNOUSERSITE": "1",
        }
        if windows:
            system_root = os.environ.get("SystemRoot")
            if not system_root:
                fail(
                    "Windows SystemRoot is required to start the isolated Python processes"
                )
            env.update(
                SystemRoot=system_root,
                TEMP=temporary,
                TMP=temporary,
                USERPROFILE=temporary,
            )
        else:
            env["PATH"] = "/usr/bin:/bin"
            if macos:
                env["TMPDIR"] = temporary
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
                str(preflight / scripts / python_name),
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
            guidance = (
                "\nUse the Python version and architecture specified for this bundle, "
                "or ask your maintainer for a bundle matched to your Mac and Python."
                if macos
                else ""
            )
            fail(
                f"wheel compatibility check failed for {sys.executable}: "
                f"{check.stderr.strip()}{guidance}"
            )

        dest.mkdir(mode=0o700)
        try:
            bootstrap_venv(dest, env)
            python = dest / scripts / python_name
            console = dest / scripts / console_name
            subprocess.run(
                [str(python), *install_args, *copies],
                check=True,
                env=env,
            )
            subprocess.run(
                [str(python), "-I", "-m", "pip", "check"], check=True, env=env
            )
            if managed:
                subprocess.run(
                    [str(python), "-IB", "-c", _MANAGED_LAUNCHER, str(console)],
                    check=True,
                    env=env,
                )
            try:
                identity_args = [str(console), "installed-identity", "--json"]
                if managed:
                    identity_args.append("--managed")
                result = subprocess.run(
                    identity_args,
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
                identity: object = json.loads(result.stdout)
            except (ValueError, TypeError):
                fail("installed console returned invalid identity JSON")
            if not is_json_object(identity):
                fail("installed console returned invalid identity JSON shape")
            data = identity.get("data")
            if not is_json_object(data):
                fail("installed console returned invalid identity JSON shape")
            if (
                identity.get("command") != "installed-identity"
                or identity.get("status") != "ok"
                or data.get("package_version") != version
                or data.get("package_payload_sha256") != payload
                or (managed and data.get("managed_runtime_profile_id") != profile_id)
            ):
                fail("installed console identity does not match the manifest")
        except Exception as exc:
            # Never delete by pathname: it may no longer refer to our directory.
            raise ValueError(
                f"{exc}. Installation is incomplete; inspect {dest} and remove it only if safe, or choose a new destination"
            ) from exc
    report_installation(str(console), platform=platform)


def display_text(message: str, stream: TextIO) -> str:
    encoding = stream.encoding or "ascii"
    return message.encode(encoding, errors="backslashreplace").decode(encoding)


def report_installation(console: str, *, platform: str) -> None:
    portable_output = platform in {"win32", "darwin"}
    display_path = display_text(console, sys.stdout) if portable_output else console
    r_path = json.dumps(console, ensure_ascii=not portable_output)
    if portable_output:
        # R string literals need one Unicode escape per code point, including
        # supplementary characters. JSON's ASCII mode uses UTF-16 surrogate pairs.
        r_path = re.sub(
            r"[^\x00-\x7f]", lambda match: f"\\U{ord(match[0]):08x}", r_path
        )
    print(f"Installed and verified: {display_path}")
    print("In the R session, select this executable for both packages:")
    print(f"Sys.setenv(RUBRICLLM_BACKEND = {r_path}, PAIRWISELLM_BACKEND = {r_path})")
    print("Then run rubricLLM::check_setup() and pairwiseLLM::check_setup().")


class _Arguments(argparse.Namespace):
    manifest: Path
    destination: Path


def main(platform: str = "linux", description: str | None = __doc__) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "manifest", type=Path, help="path to the trusted local verification manifest"
    )
    parser.add_argument(
        "destination", type=Path, help="new directory for the isolated backend"
    )
    args = parser.parse_args(namespace=_Arguments())
    try:
        install(args.manifest, args.destination, platform=platform)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        message = f"Installation failed: {exc}"
        if platform in {"win32", "darwin"}:
            message = display_text(message, sys.stderr)
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
