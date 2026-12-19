"""Exercise the paid-campaign entry points under offline synthetic providers."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import pytest
from test_vertex_batch_study import VertexService, install_vertex_fixture

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from scripts.gemini_batch_fixture import CONFIGURED_KEY, Service, installed
from scripts.gemini_batch_retry_qualification import main


@pytest.mark.parametrize("backend", ["developer", "vertex"])
@pytest.mark.parametrize("study", ["rubric", "comparative"])
def test_qualification_records_candidate_and_builds_one_private_packet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: Literal["developer", "vertex"],
    study: Literal["rubric", "comparative"],
) -> None:
    root = tmp_path / "campaign"

    def call(*args: str) -> str:
        monkeypatch.setattr(sys, "argv", ["campaign", *args])
        main()
        return capsys.readouterr().out

    with ExitStack() as offline:
        comparative = study == "comparative"
        service = None
        vertex = VertexService(comparative=comparative) if backend == "vertex" else None
        if vertex is not None:
            vertex.failure_limit = 1
            install_vertex_fixture(monkeypatch, vertex)
        else:
            service_root = tmp_path / "mock"
            service_root.mkdir()
            service = Service(service_root)
            service.set("study_prepare", True)
            service.set("model", "models/gemini-3.5-flash-lite")
            service.set("pairwise", comparative)
            service.set("study_failure_count", 1)
            service.set("study_pure_success", True)
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
            monkeypatch.setenv("GEMINI_API_KEY", CONFIGURED_KEY)
            offline.enter_context(installed(service, configured=True))

        planned = json.loads(call("plan", backend, str(root)))
        assert planned["campaign"]["original_request_cap"] == 4
        with pytest.raises(SystemExit) as invalid:
            call(
                "submit-original",
                str(root),
                study,
                "--authorized-plan-sha256",
                "0" * 64,
            )
        assert invalid.value.code == 2
        if service is not None:
            assert service.calls() == []
        else:
            assert vertex is not None and vertex.creates == 0
        capsys.readouterr()
        approval = ("--authorized-plan-sha256", planned["plan_sha256"])
        call("submit-original", str(root), study, *approval)
        call("collect-original", str(root), study, *approval)
        recorded = json.loads(call("inspect", str(root), study))
        inspected = recorded["retry_inspection"]
        assert inspected["dispatch_qualified"] is False
        (candidate,) = inspected["candidates"]
        packet = Path(
            call(
                "prepare-replay",
                str(root),
                study,
                "--bundle-id",
                recorded["audit"]["bundle_id"],
                "--request-uid",
                candidate["request_uid"],
            ).strip()
        )
        replay = json.loads(packet.read_bytes())
        row = replay["proposed_new_wire_row"]
        assert replay["original_candidate"]["request_uid"] == candidate["request_uid"]
        assert bytes_digest(canonical_bytes(row["request"])) == replay["request_sha256"]
        assert (
            replay["original_wire_row_sha256"] != replay["proposed_new_wire_row_sha256"]
        )
        if service is not None:
            assert service.calls().count("create") == 1
        else:
            assert vertex is not None and vertex.creates == 1
