"""Real pinned-backend artifacts and isolated installs from committed source."""

import json
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import pytest

from judgmentllm import __version__
from judgmentllm.installed_identity import InstalledIdentityV1
from scripts import smoke_install as smoke


@pytest.mark.parametrize("source_newline", ["\n", "\r\n"])
@pytest.mark.parametrize("metadata_newline", ["\n", "\r\n"])
def test_readme_metadata_preserves_complete_text_across_platform_newlines(
    tmp_path: Path, source_newline: str, metadata_newline: str
) -> None:
    from scripts.audit_distribution import readme_description

    content = "# Synthetic café 雪\n\nKeep `001` and **all** Markdown content.\n"
    path = tmp_path / "README.md"
    path.write_bytes(content.replace("\n", source_newline).encode("utf-8"))
    raw = (
        "Metadata-Version: 2.4\nName: synthetic\nDescription-Content-Type: text/markdown\n\n"
        + content
    ).replace("\n", metadata_newline)
    metadata = BytesParser().parsebytes(raw.encode("utf-8"))
    assert readme_description(metadata) == path.read_text(encoding="utf-8").strip()
    assert readme_description(metadata) == content.strip()


@pytest.mark.serial
def test_committed_distribution_manifest_and_isolated_installs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "distribution"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/audit_distribution.py"),
            "--source",
            str(root),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["passed"] and report["runtime_members_identical"]
    assert report["isolated_installs"] == ["wheel", "sdist"]
    identity = InstalledIdentityV1.model_validate_json(
        json.dumps(report["installed_identity"])
    )
    assert identity.package_version == __version__
    assert identity.named_batch_audit_verification.audit_schema_versions == (1, 2, 3, 4)


@pytest.mark.parametrize("offline", [False, True])
def test_smoke_installer_preserves_default_and_explicit_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    installations: list[bool] = []
    auth_checks: list[tuple[Path, Path]] = []

    def verify_auth(console: Path, *, cwd: Path) -> None:
        auth_checks.append((console, cwd))

    def execute(command: list[str], **kwargs: Any) -> str:
        if "install" in command:
            installations.append(kwargs["offline"])
        if "--json" in command:
            exported = tmp_path / "smoke.csv"
            exported.write_text("synthetic", encoding="utf-8")
            return json.dumps(
                {
                    "schema_version": 1,
                    "run_id": "smoke",
                    "run_status": "completed",
                    "data": {"valid": True, "results": 1},
                    "artifacts": {"export": str(exported)},
                }
            )
        if "--help" in command:
            return "--help --version"
        if "--version" in command:
            return f"judgmentllm {__version__}"
        if "-c" in command:
            return __version__
        return "rubric_scores_only Synthetic installation response."

    monkeypatch.setattr(smoke, "run", execute)
    monkeypatch.setattr(smoke, "verify_auth_console", verify_auth)
    smoke.smoke_install(
        "uv",
        tmp_path / "package.whl",
        tmp_path / "constraints",
        tmp_path,
        offline=offline,
    )
    assert installations == [offline]
    binaries = tmp_path / "venv" / ("Scripts" if sys.platform == "win32" else "bin")
    console = binaries / (
        "judgmentllm.exe" if sys.platform == "win32" else "judgmentllm"
    )
    assert auth_checks == [(console, tmp_path)]


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "extra_json",
        "wrong_exit",
        "wrong_order",
        "stdout_secret",
        "stderr_secret",
    ],
)
def test_installed_auth_smoke_validates_process_results_without_exposing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "SyntheticInheritedAuthMustBeExcluded")
    monkeypatch.setenv("openai_api_key", "SyntheticInheritedAuthMustBeExcluded")
    monkeypatch.setenv(
        "GOOGLE_APPLICATION_CREDENTIALS", "SyntheticInheritedADCExcluded"
    )
    calls: list[list[str]] = []
    order = [
        "openai",
        "anthropic",
        "gemini",
        "vertex",
        "together",
        "ollama",
        "typesafe",
    ]

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        environment = kwargs["env"]
        if any(
            name.upper() in smoke.AUTH_ENVIRONMENT and name != "OPENAI_API_KEY"
            for name in environment
        ):
            pytest.fail("Auth smoke forwarded an inherited authentication setting")
        configured = "OPENAI_API_KEY" in environment
        if (
            configured
            and environment["OPENAI_API_KEY"] == "SyntheticInheritedAuthMustBeExcluded"
        ):
            pytest.fail("Auth smoke forwarded an inherited API key")
        if kwargs["cwd"] != tmp_path or kwargs["timeout"] != 30:
            pytest.fail("Auth smoke lost its isolated working directory or timeout")
        if not kwargs["capture_output"] or kwargs["encoding"] != "utf-8":
            pytest.fail("Auth smoke lost its controlled UTF-8 output capture")
        required = [
            command[index + 1]
            for index, part in enumerate(command)
            if part == "--require"
        ]
        satisfied = not required or required == ["ollama"] or configured
        value: dict[str, Any] = {
            "schema_version": 1,
            "command": "auth status",
            "status": "ok" if satisfied else "error",
            "run_id": None,
            "run_status": None,
            "artifacts": {},
            "data": {
                "providers": [
                    {
                        "provider": name,
                        "status": "configured" if configured else "missing",
                    }
                    for name in order
                ],
                "required_providers": ["openai", "ollama"] if configured else required,
                "requirements_met": satisfied,
            },
            "error": None if satisfied else {"category": "validation"},
        }
        if fault == "wrong_order":
            value["data"]["providers"].reverse()
        stdout = json.dumps(value)
        stderr = ""
        if fault == "extra_json":
            stdout += "\n{}"
        elif fault == "stdout_secret":
            stdout += "SyntheticInstalledOfflineCredential-éλ"
        elif fault == "stderr_secret":
            stderr = "SyntheticInstalledOfflineCredential-éλ"
        code = (
            (2 if satisfied else 0)
            if fault == "wrong_exit"
            else (0 if satisfied else 2)
        )
        return subprocess.CompletedProcess(command, code, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(smoke.subprocess, "run", execute)
    console = tmp_path / "synthetic-console"
    if fault == "none":
        smoke.verify_auth_console(console, cwd=tmp_path)
        assert calls == [
            [str(console), "auth", "status", "--json"],
            [str(console), "auth", "status", "--json", "--require", "openai"],
            [str(console), "auth", "status", "--json", "--require", "vertex"],
            [str(console), "auth", "status", "--json", "--require", "ollama"],
            [
                str(console),
                "auth",
                "status",
                "--json",
                "--require",
                "ollama,openai",
                "--require",
                "openai",
            ],
        ]
    else:
        with pytest.raises(AssertionError, match="Installed.*auth") as failure:
            smoke.verify_auth_console(console, cwd=tmp_path)
        if "SyntheticInstalledOfflineCredential" in str(failure.value):
            pytest.fail("Auth smoke failure exposed credential material")
        assert len(calls) == 1
