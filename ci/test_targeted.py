"""Focused offline regressions for the optional Extended diagnostic."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

import pytest

from ci import targeted
from scripts.cli_process_windows import WindowsProcessCleanupError


def test_redacts_windows_scratch_root_in_raw_and_escaped_output() -> None:
    root = PureWindowsPath(r"C:\jllm-123")
    path = str(root / "b" / "t" / "collector")
    lines = [
        path,
        path.replace("\\", "/").lower(),
        repr(path),
        json.dumps(path),
        json.dumps(json.dumps(path)),
        r"\\?\c:\\JLLM-123\b/t\collector",
        r"C:\somewhere-else\b\t\collector",
    ]

    text = targeted.redact_scratch_paths("\n".join(lines), root)

    assert text.count("<scratch>") == 6
    assert "jllm-123" not in text.lower()
    assert text.splitlines()[-1] == lines[-1]


@pytest.mark.parametrize("can_reap", [True, False])
def test_timed_out_base_reaps_before_head_or_reports_unattempted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    can_reap: bool,
) -> None:
    active: list[str] = []

    class Process:
        def __init__(
            self,
            command: list[str],
            cwd: Path,
            stdout: BinaryIO,
            stderr: BinaryIO,
            *,
            environment: Mapping[str, str],
        ) -> None:
            assert not active, "the prior job still owns processes"
            assert stdout is stderr
            self.role = cwd.parent.name
            active.append(self.role)
            self.times_out = self.role == "b" and "pytest" in command
            if "checkout" in command:
                (cwd / "uv.lock").write_text("fixture", encoding="utf-8")
            if "rev-parse" in command:
                index = 0 if self.role == "b" else 1
                stdout.write(targeted.SOURCES[index][1].encode())
            if "pytest" in command and not self.times_out:
                assert environment["UV_OFFLINE"] == "1"
                report_arg = next(
                    arg for arg in command if arg.startswith("--junitxml=")
                )
                name = targeted.NODE.split("::")[1]
                Path(report_arg.split("=", 1)[1]).write_text(
                    f'<testsuite><testcase name="{name}"/></testsuite>',
                    encoding="utf-8",
                )

        def wait(self, timeout: int) -> int | None:
            if self.times_out:
                assert timeout == 300
                return None
            return 0

        def close(self) -> None:
            if self.times_out and not can_reap:
                raise WindowsProcessCleanupError("synthetic wait failure")
            assert active.pop() == self.role

    monkeypatch.setattr(targeted, "WindowsProcess", Process)

    assert targeted.compare_sources(tmp_path, "git", "uv") == 1
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    finished = [
        (r["role"], r["outcome"]) for r in records if r["event"] == "leg_finished"
    ]
    if can_reap:
        assert not active
        assert finished == [("base", "failed"), ("head", "passed")]
        assert any(r.get("timeout_seconds") == 300 for r in records)
    else:
        assert active == ["b"] and not (tmp_path / "h").exists()
        assert finished == [("base", "cleanup_unconfirmed")]
        assert records[-1]["event"] == "leg_not_run" and records[-1]["role"] == "head"
