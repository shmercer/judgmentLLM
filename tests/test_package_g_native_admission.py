"""Exact offline verification of Package G's separate ordinary qualification suite."""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import json
import socket
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import httpx2
import pytest
from reasoning_fixture import response_body
from study_fixture import KEY, PACKAGE, SOURCE, assessment, seal

from judgmentllm.config import RunSpecV3
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.study import budget, execution, plans
from judgmentllm.study.budget import BudgetLedger, BudgetStop
from judgmentllm.study.definitions import PACKAGE_G_LIMITS, PACKAGE_G_NATIVE_ADMISSION
from judgmentllm.study.records import Authorization, Proposal

EXPECTED_R_WIRE = (
    "fe134e7a27af3b03e292c603ab2c27b8abd08109c14295277a352aad55f0c6ec",
    "7930e74e89070d4f4bd63ddbeacb642a7fc985b42c52e38f5244ef09a47a6f02",
    "d2c7599217e99084b938ab8672d24ed9dd5f710a547be7ac971363bc8df08cb8",
    "18a0626f2dee74a2104c876afb7b9338c08b102338935c099979c07b902774bf",
    "73e57d040ce6183c009fffd4fb6b82c9642ec35bc7877ec0f66d2802b8b27a09",
    "35653ea5e9a501700de151f65fc34c749d274eb8713d3268714e6498fc7b40ea",
)


def consent(proposal: Proposal, expires_at: datetime) -> Authorization:
    calls, usd, seconds = PACKAGE_G_LIMITS
    return Authorization(
        proposal_sha256=proposal.digest,
        source_commit=SOURCE,
        suite=proposal.suite,
        maximum_calls=calls,
        ceiling_usd=usd,
        elapsed_seconds=seconds,
        campaign_calls=calls,
        campaign_usd=usd,
        campaign_seconds=seconds,
        authorized_at=datetime.now(UTC) - timedelta(days=1),
        expires_at=expires_at,
        authorized_by="synthetic-reviewer",
        accept_billable_calls=True,
        accept_synthetic_capture=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("finding", [None, "anthropic", "gemini", "expiry"])
async def test_exact_six_guarded_sdk_sends_and_expiry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, finding: str | None
) -> None:
    monkeypatch.setattr(plans, "_source_commit", lambda: SOURCE)
    monkeypatch.setattr(execution, "_source_commit", lambda: SOURCE)
    monkeypatch.setattr(
        "judgmentllm.study.budget._global_lock_path", lambda: tmp_path / "study.lock"
    )
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, KEY)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("Provider egress is forbidden")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    if finding == "expiry":
        clock_shift = timedelta(0)
        append_original = BudgetLedger._append

        class CampaignClock(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = None) -> datetime:
                return datetime.now(tz) + clock_shift

        def append(ledger: BudgetLedger, **kwargs: Any) -> budget.Event:
            nonlocal clock_shift
            event = append_original(ledger, **kwargs)
            if event.kind == "reserve":
                clock_shift = timedelta(minutes=16)
            return event

        monkeypatch.setattr(budget, "datetime", CampaignClock)
        monkeypatch.setattr(BudgetLedger, "_append", append)

    sent: list[bytes] = []
    original = execution.adapter_for

    def intercepted(spec: RunSpecV3, guard: execution._StudyGuard):
        body, headers = response_body(spec, assessment(spec))
        if spec.provider == finding:
            if spec.provider == "anthropic":
                del body["usage"]["cache_creation_input_tokens"]
            if spec.provider == "gemini":
                del body["usageMetadata"]["thoughtsTokenCount"]

        def forward(request: httpx2.Request) -> httpx2.Response:
            assert guard.case is not None
            assert request.content == guard.case.request_body_utf8.encode()
            sent.append(bytes(request.content))
            return httpx2.Response(200, json=body, headers=headers, request=request)

        return original(spec, guard, http_transport=httpx2.MockTransport(forward))

    monkeypatch.setattr(execution, "adapter_for", intercepted)
    draft_dir = tmp_path / "draft"
    draft = plans.build_proposal(PACKAGE, draft_dir, PACKAGE_G_NATIVE_ADMISSION)
    assert draft.status == "blocked" and draft.authorized_calls == 0
    assert tuple(case.payload_sha256 for case in draft.calls) == EXPECTED_R_WIRE
    assert len(plans.suite_selections("native_pilot")) == 42
    assert [case.sdk_version for case in draft.calls[-2:]] == ["3.5.0", "3.5.0"]
    proofs = tmp_path / "proofs"
    evidence = seal(draft, proofs)
    directory = tmp_path / "proposal"
    proposal = plans.build_proposal(
        PACKAGE,
        directory,
        PACKAGE_G_NATIVE_ADMISSION,
        eligibilities=tuple(
            case.eligibility for case in evidence.calls if case.eligibility
        ),
        prices=tuple(case.price for case in evidence.calls if case.price),
        proofs=proofs,
    )
    campaign = tmp_path / "campaign"
    with pytest.raises(ValueError, match="exact sealed proposal"):
        execution.verify_admission(
            draft_dir,
            draft.digest,
            consent(draft, datetime.now(UTC) + timedelta(minutes=15)),
            proofs,
        )
    with pytest.raises(BudgetStop, match="expired"):
        await execution.execute(
            directory,
            proposal.digest,
            campaign,
            consent(proposal, datetime.now(UTC) - timedelta(seconds=1)),
            proofs,
        )
    assert not sent
    approval = consent(proposal, datetime.now(UTC) + timedelta(minutes=15))
    first = await execution.execute(
        directory, proposal.digest, campaign, approval, proofs, max_new_cases=1
    )
    if finding == "expiry":
        assert first["suite_execution_state"] == "held"
        assert first["campaign_reserved_calls"] == 1 and not sent
        reopened = execution.report(directory, proposal.digest, campaign)
        assert (
            reopened["suite_execution_state"] == "held"
            and reopened["campaign_reserved_calls"] == 1
        )
        return
    assert first["campaign_reserved_calls"] == len(sent) == 1
    completed = await execution.execute(
        directory, proposal.digest, campaign, approval, proofs
    )
    if finding:
        case_index = 2 if finding == "anthropic" else 4
        row = completed["calls"][case_index]
        assert completed["campaign_reserved_calls"] == len(sent) == case_index + 1
        assert completed["suite_execution_state"] == "held"
        assert row["canonical_valid"] and row["result_count"] == 12
        assert (
            row["usage"]["input_tokens"] is not None
            and row["usage"]["output_tokens"] is not None
        )
        count = (
            "billable_input_tokens"
            if finding == "anthropic"
            else "billable_output_tokens"
        )
        assert row[count] is None
        repeated = await execution.execute(
            directory, proposal.digest, campaign, approval, proofs
        )
        assert (
            repeated["suite_execution_state"] == "held" and len(sent) == case_index + 1
        )
        return
    assert completed["campaign_reserved_calls"] == len(sent) == 6
    assert completed["suite_execution_state"] == "complete"
    assert all(
        row["canonical_valid"] and row["usage"] and not row["live_qualified"]
        for row in completed["calls"]
    )
    assert [row["result_count"] for row in completed["calls"]] == [12, 1] * 3
    for row in completed["calls"][1::2]:
        assert row["original_and_presented_orders"] == [
            {
                "original_order": ["001", "002"],
                "presented_order": ["001", "002"],
                "winner_id": "001",
            }
        ]
    repeated = await execution.execute(
        directory, proposal.digest, campaign, approval, proofs
    )
    assert repeated["suite_execution_state"] == "complete" and len(sent) == 6
    settings = json.loads((campaign / "campaign.json").read_text())
    assert (settings["max_calls"], settings["usd"], settings["active_seconds"]) == (
        6,
        "0.10",
        900,
    )
    assert not (campaign / "campaign-extension.json").exists()
    assert (
        len(
            [
                event
                for event in BudgetLedger(campaign).events()
                if event.kind == "reserve"
            ]
        )
        == 6
    )
    with pytest.raises(ValueError, match="Immutable campaign artifact differs"):
        await execution.execute(
            directory, proposal.digest, tmp_path / "other-campaign", approval, proofs
        )
    assert len(sent) == 6


def test_proof_returns_the_bytes_it_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    approved = b'{"synthetic":true}'
    digest = bytes_digest(approved)
    path = tmp_path / (digest + ".json")
    path.write_bytes(approved)
    observed = iter((approved, b'{"unapproved":true}'))
    original = Path.read_bytes

    def read(file: Path) -> bytes:
        return next(observed) if file == path else original(file)

    monkeypatch.setattr(Path, "read_bytes", read)
    assert execution._proof(tmp_path, digest) == approved
    with pytest.raises(ValueError, match="Independent evidence commitment differs"):
        execution._proof(tmp_path, digest)
