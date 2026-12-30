"""The offline CLI reports wheel metadata and fails closed without it."""

import base64
import hashlib
import json
from importlib import metadata
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgmentllm import __version__, installed_identity
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.installed_identity import InstalledIdentityV1
from judgmentllm.persistence import authority_runtime
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntime,
    CompatibleAuthorityRuntime,
)

_HASH = "sha256=" + "A" * 43
_PACKAGE_RECORDS = (
    f"judgmentllm/__init__.py,{_HASH},100",
    f"judgmentllm/cli.py,{_HASH},100",
    f"judgmentllm/installed_identity.py,{_HASH},100",
    f"judgmentllm/execution/batch_exports.py,{_HASH},100",
    f"judgmentllm/templates/rubric.jinja2,{_HASH},100",
)
_RESOLVE_PATH = Path.resolve


def _redirect_installed_path(
    monkeypatch: pytest.MonkeyPatch, destination: Path
) -> None:
    # Coverage uses the module's __file__ to identify executed source. Model
    # the installed location at path resolution without changing that identity.
    source = Path(installed_identity.__file__)

    def resolve(path: Path, strict: bool = False) -> Path:
        return _RESOLVE_PATH(destination if path == source else path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)


@pytest.fixture
def distribution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    info = tmp_path / f"judgmentllm-{__version__}.dist-info"
    info.mkdir()
    (info / "WHEEL").write_text("Wheel-Version: 1.0\n", encoding="utf-8")
    (info / "METADATA").write_text(f"Version: {__version__}\n", encoding="utf-8")
    (info / "RECORD").write_text("\n".join(_PACKAGE_RECORDS), encoding="utf-8")

    def installed_distribution(name: str) -> metadata.Distribution:
        assert name == "judgmentllm"
        return metadata.Distribution.at(info)

    monkeypatch.setattr(metadata, "distribution", installed_distribution)
    _redirect_installed_path(
        monkeypatch, tmp_path / "judgmentllm/installed_identity.py"
    )
    return info


def test_installed_identity_uses_only_packaged_hashes(distribution: Path) -> None:
    runner = CliRunner()
    arguments = ["installed-identity", "--json"]
    first = runner.invoke(app, arguments)
    assert (first.exit_code, first.stderr) == (0, "")
    envelope = ControlEnvelope.model_validate_json(first.stdout)
    assert (envelope.command, envelope.status, envelope.error) == (
        "installed-identity",
        "ok",
        None,
    )
    assert (envelope.run_id, envelope.run_status, envelope.artifacts) == (
        None,
        None,
        {},
    )
    identity = InstalledIdentityV1.model_validate_json(json.dumps(envelope.data))
    assert identity.package_version == __version__
    assert identity.named_batch_audit_verification.audit_schema_versions == (1, 2, 3, 4)

    record = distribution / "RECORD"
    installer_rows = ("../../../bin/judgmentllm,,", "judgmentllm/__pycache__/cli.pyc,,")
    record.write_text(
        "\r\n".join((*installer_rows, *reversed(_PACKAGE_RECORDS))), encoding="utf-8"
    )
    assert runner.invoke(app, arguments).stdout == first.stdout

    changed = _PACKAGE_RECORDS[-1].replace("sha256=A", "sha256=B")
    record.write_text("\n".join((*_PACKAGE_RECORDS[:-1], changed)), encoding="utf-8")
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0
    changed_data = ControlEnvelope.model_validate_json(result.stdout).data
    assert changed_data.pop("package_payload_sha256") != identity.package_payload_sha256
    assert changed_data == identity.model_dump(
        mode="json", exclude={"package_payload_sha256"}
    )


@pytest.mark.parametrize(
    "fault", ["absent", "editable", "unhashed", "malformed", "shadowed", "unresolved"]
)
def test_installed_identity_fails_closed(
    distribution: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    record = distribution / "RECORD"
    if fault == "absent":
        record.unlink()
    elif fault == "editable":
        record.write_text(f"_judgmentllm.pth,{_HASH},100", encoding="utf-8")
    elif fault == "unhashed":
        record.write_text(
            "\n".join(_PACKAGE_RECORDS).replace(_HASH, ""), encoding="utf-8"
        )
    elif fault == "malformed":
        record.write_text(
            "\n".join((*_PACKAGE_RECORDS, '"sensitive marker')), encoding="utf-8"
        )
    elif fault == "shadowed":
        _redirect_installed_path(
            monkeypatch, distribution.parent / "shadowed/installed_identity.py"
        )
    else:
        identity_path = distribution.parent / "judgmentllm/installed_identity.py"
        original_resolve = Path.resolve

        def resolve(path: Path, strict: bool = False) -> Path:
            if path == identity_path:
                raise RuntimeError("Unresolved package path with sensitive marker")
            return original_resolve(path, strict=strict)

        monkeypatch.setattr(Path, "resolve", resolve)

    result = CliRunner().invoke(app, ["installed-identity", "--json"])
    assert result.exit_code == 2
    envelope = ControlEnvelope.model_validate_json(result.stdout)
    assert envelope.command == "installed-identity" and envelope.status == "error"
    assert envelope.data == {} and envelope.artifacts == {}
    assert (
        envelope.error is not None
        and envelope.error.category == "unsupported_capability"
    )
    assert envelope.error.message == (
        "Installed build identity is unavailable. Use a non-editable "
        "JudgmentLLM wheel installation with its build metadata intact."
    )
    assert envelope.error.retryable is False
    assert "sensitive marker" not in result.output


@pytest.mark.parametrize("compatible", [False, True])
def test_managed_identity_verifies_the_actual_wheel_payload(
    distribution: Path, monkeypatch: pytest.MonkeyPatch, compatible: bool
) -> None:
    profile: AuthorityRuntime | CompatibleAuthorityRuntime
    if compatible:
        policy = authority_runtime._COMPATIBLE_PROFILES[  # pyright: ignore[reportPrivateUsage]
            ("linux", "x86_64")
        ]
        profile = CompatibleAuthorityRuntime(policy, "3.12.15", "3.53.1")
    else:
        profile = AuthorityRuntime(
            "linux", "unix", "1" * 64, "2" * 64, "3" * 64, "4" * 64
        )
    monkeypatch.setattr(
        installed_identity, "require_authority_runtime", lambda: profile
    )
    payload = b"fixture for installed package verification"
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
    )
    rows: list[str] = []
    for row in _PACKAGE_RECORDS:
        name, _, _ = row.split(",")
        path = distribution.parent / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
        rows.append(f"{name},sha256={digest},{len(payload)}")
    (distribution / "RECORD").write_text("\n".join(rows), encoding="utf-8")
    invoke = CliRunner().invoke
    arguments = ["installed-identity", "--managed", "--json"]
    result = invoke(app, arguments)
    assert result.exit_code == 0, result.output
    data = ControlEnvelope.model_validate_json(result.stdout).data
    assert data["managed_runtime_profile_id"] == profile.profile_id
    if isinstance(profile, CompatibleAuthorityRuntime):
        assert data["managed_installation_version"] == 2
        assert data["managed_runtime_contract_version"] == 1
        assert data["runtime_archive_sha256"] is None
        assert data["runtime_platform"] == "linux"
        assert data["runtime_architecture"] == "x86_64"
        assert data["runtime_python_version"] == "3.12.15"
        assert data["runtime_sqlite_version"] == "3.53.1"
        assert data["runtime_filesystem"] == "ext4"
    else:
        assert data["managed_installation_version"] == 1
        assert data["runtime_archive_sha256"] == profile.archive_sha256

    (distribution.parent / "judgmentllm/cli.py").write_bytes(b"changed payload")
    result = invoke(app, arguments)
    assert result.exit_code == 2, result.output
    error = ControlEnvelope.model_validate_json(result.stdout).error
    assert error is not None and "payload failed verification" in error.message
    assert invoke(app, ["installed-identity", "--json"]).exit_code == 0
