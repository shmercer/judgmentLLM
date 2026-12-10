"""Exercise the exact #39 Haiku approval through independent console processes."""

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_study_batch_cli import (
    BATCH,
    HAIKU,
    ROOT,
    STUDY_EXPIRY,
    cli,
    prepare_study,
    store_bytes,
)
from test_anthropic_study_batch_cli import (
    pytestmark as pytestmark,
)
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm.config import load_run_spec
from judgmentllm.execution._anthropic_batch_admission import _store_identity  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from scripts.anthropic_batch_fixture import Service

ITEM = "essay_demo_001"
TRAIT = "introductory_sentence"
KEY = b"synthetic-anthropic-carrier-alpha-key"


def signed_policy(seal: str, policy: dict[str, Any]) -> dict[str, Any]:
    packet = {
        name: value for name, value in policy.items() if name != "account_key_mac"
    }
    signed = [
        "anthropic-haiku-batch-account-v1",
        seal,
        STUDY_EXPIRY.isoformat(),
        packet,
    ]
    signed_bytes = json.dumps(
        signed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return packet | {"account_key_mac": hmac.digest(KEY, signed_bytes, "sha256").hex()}


def haiku_case(
    root: Path,
    *,
    capture: str = "full",
) -> tuple[Service, tuple[str, ...], tuple[str, ...], Path, dict[str, Any]]:
    source = (
        ROOT
        / "examples/study-native/sources/rubric/configs"
        / "claude_haiku_5_5__one_trait_score_only.yaml"
    )
    spec = load_run_spec(source).model_dump(mode="json")
    spec["rubric"]["traits"] = [
        trait for trait in spec["rubric"]["traits"] if trait["trait_id"] == TRAIT
    ]
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    spec["execution"]["mode"] = "batch_native"
    spec["generation"] = {"max_output_tokens": 2048}
    spec["capture"] = capture
    spec["output_path"] = str(root / "output")
    config = root / "config.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    service, scope, approval, run = prepare_study(
        root, config, HAIKU, capture, max_members=1
    )
    repo = ReadOnlyRepository(root / "store")
    with repo:
        (row,) = repo.connection.execute("SELECT record_json FROM batch_preparations")
        store_identity = _store_identity(repo)
    shard = json.loads(row[0])
    wheel = os.environ.get("JUDGMENTLLM_TEST_HAIKU_WHEEL")
    assert bool(wheel) == bool(os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON"))
    wheel_sha256 = (
        hashlib.sha256(Path(wheel).read_bytes()).hexdigest() if wheel else "a" * 64
    )
    assert shard["member_count"] == 1
    policy = service.get("study_policy") | {
        "schema_version": 1,
        "max_request_bytes": shard["input"]["byte_length"],
        "max_output_tokens_per_member": 2048,
        "bounded_spend_microusd": 712,
        "approved_spend_microusd": 800,
        "approved_retention_days": 29,
        "retention_start": "batch_creation",
        "zero_data_retention": False,
        "pricing_scope": "cache_off_short_context",
        "billable_input_token_bound": 4000,
        "input_microusd_per_million_tokens": 50_000,
        "output_microusd_per_million_tokens": 250_000,
        "wheel_sha256": wheel_sha256,
        "store_identity_sha256": store_identity,
        "account_evidence_sha256": "1" * 64,
        "input_bound_evidence_sha256": "2" * 64,
        "price_evidence_sha256": "3" * 64,
        "retention_evidence_sha256": "4" * 64,
        "account_nonce": "5" * 64,
        "item": {
            "schema_version": 1,
            "bus_id": "a" * 32,
            "owner": ":1.7",
            "path": "/org/freedesktop/secrets/collection/offline/item",
            "created": 42,
        },
    }
    policy = signed_policy(scope[-1], policy)
    service.set("study_keyring_policy", policy)
    service.set(
        "message_override",
        json.dumps({"scores": [{"trait_id": TRAIT, "category_label": "2"}]}),
    )
    return service, scope, approval, Path(run), policy


def invoke(root: Path, *args: str, **kwargs: Any) -> dict[str, Any]:
    return cli(root, *args, mode="keyring", **kwargs)


def assert_one_create(service: Service) -> None:
    assert [path for method, path in service.events() if method == "POST"] == [BATCH]
    assert not any(method == "LOOKUP" for method, _ in service.events())


def test_installed_haiku_keyring_binds_scope_and_recovers_original_receipt(
    tmp_path: Path, archived_previews: tuple[dict[str, Any], list[dict[str, Any]]]
) -> None:
    service, scope, approval, run, policy = haiku_case(tmp_path)
    original = store_bytes(tmp_path)
    cli(tmp_path, *approval, mode="closed", code=2)
    cli(tmp_path, "batch", "submit", *scope, mode="closed", code=2)
    cli(tmp_path, "batch", "submit", *scope[:-2], mode="closed", code=2)
    invoke(tmp_path, *approval[:-1], "0" * 64, code=2)
    invoke(tmp_path, "batch", "submit", *scope, code=1)
    invoke(tmp_path, "batch", "collect", *scope, "--max-io-steps", "1025", code=2)
    service.set("study_now", STUDY_EXPIRY.isoformat())
    invoke(tmp_path, *approval, code=2)
    service.set("study_now", "2030-01-01T00:00:00+00:00")
    for update, code in (
        ({"wheel_sha256": "0" * 64}, 1),
        ({"max_request_bytes": policy["max_request_bytes"] - 1}, 1),
        ({"max_output_tokens_per_member": 2047}, 1),
        ({"bounded_spend_microusd": 711}, 2),
        ({"approved_spend_microusd": 711}, 2),
        ({"approved_retention_days": 28}, 2),
        ({"bounded_retention_days": 30, "approved_retention_days": 30}, 2),
        ({"zero_data_retention": True}, 2),
        ({"zero_data_retention": 0}, 2),
        ({"routing": "workspace_header"}, 2),
        ({"max_members": 2}, 2),
        ({"billable_input_token_bound": 0}, 2),
    ):
        service.set("study_keyring_policy", policy | update)
        invoke(tmp_path, *approval, code=code)
    service.set(
        "study_keyring_policy",
        {k: v for k, v in policy.items() if k != "account_evidence_sha256"},
    )
    invoke(tmp_path, *approval, code=2)

    other_store = tmp_path / "other-reviewed-store"
    other_store.mkdir(mode=0o700)
    with Repository(other_store):
        pass
    other = ReadOnlyRepository(other_store)
    with other:
        other_identity = _store_identity(other)
    assert other_identity != policy["store_identity_sha256"]
    service.set(
        "study_keyring_policy",
        signed_policy(scope[-1], policy | {"store_identity_sha256": other_identity}),
    )
    invoke(tmp_path, *approval, code=1)
    assert service.events() == [] and store_bytes(tmp_path) == original

    service.set("study_keyring_policy", policy | {"account_key_mac": "0" * 64})
    invoke(tmp_path, *approval, code=1)
    assert service.events().count(("KEYRING", "GetSecret")) == 1
    assert all(method == "KEYRING" for method, _ in service.events())
    assert store_bytes(tmp_path) == original

    service.set("study_keyring_policy", policy)
    assert invoke(tmp_path, *approval)["data"]["approved"] is True
    approved = json.loads((run / "batch/anthropic-study-approval.json").read_bytes())
    assert approved["routing"] == "credential_scoped"
    assert approved["expires_at"] == "2030-01-01T00:05:00Z"
    for case in (
        "new_bus",
        "new_owner",
        "new_item",
        "new_selector",
        "locked",
        "missing",
        "new_key",
    ):
        service.set("keyring_case", case)
        before = len(service.events())
        invoke(tmp_path, "batch", "submit", *scope, code=1)
        events = service.events()[before:]
        assert events and all(method == "KEYRING" for method, _ in events)
        assert ("KEYRING", "SearchItems") not in events
        assert (("KEYRING", "GetSecret") in events) == (case == "new_key")
    service.set("keyring_case", "original")

    invoke(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    (receipt,) = (run / "batch/operations").glob("*.json")
    original_receipt = receipt.read_bytes()
    job = BATCH + "/" + json.loads(original_receipt)["remote_id"]
    body = service.body()
    (wire,) = json.loads(body)["requests"]
    (sample,) = [
        row["files"]["00.payload.json"]
        for row in archived_previews[1]
        if (row["model"], row["scenario"], row["tier"])
        == (HAIKU, "independent_scores", "standard_only")
        and f"Trait ID: `{TRAIT}`" in row["files"]["00.prompt.txt"]
    ]
    assert wire["params"] == json.loads(sample)
    assert len(body) == policy["max_request_bytes"]
    before = service.events()

    detached = receipt.with_suffix(".detached")
    receipt.rename(detached)
    try:
        invoke(tmp_path, "batch", "resume", *scope, code=3)
    finally:
        detached.rename(receipt)
    receipt.write_bytes(original_receipt.replace(b"msgbatch_1", b"msgbatch_2"))
    try:
        invoke(tmp_path, "batch", "resume", *scope, code=1)
    finally:
        receipt.write_bytes(original_receipt)
    service.set("study_keyring_policy", policy | {"price_evidence_sha256": "6" * 64})
    invoke(tmp_path, "batch", "collect", *scope, code=1)
    service.set("study_keyring_policy", policy)
    service.set("study_now", STUDY_EXPIRY.isoformat())
    invoke(tmp_path, "batch", "collect", *scope, code=2)
    service.set("study_now", "2030-01-01T00:00:00+00:00")
    invoke(tmp_path, "batch", "submit", *scope, code=1)
    assert service.events() == before

    original_store = store_bytes(tmp_path)
    service.set("keyring_case", "new_key")
    invoke(tmp_path, "batch", "resume", *scope, code=1)
    rejected = service.events()[len(before) :]
    assert rejected.count(("KEYRING", "GetSecret")) == 1
    assert all(method == "KEYRING" for method, _ in rejected)
    assert store_bytes(tmp_path) == original_store
    service.set("keyring_case", "original")

    partial = invoke(
        tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3
    )
    assert partial["data"]["batch"]["accepted_jobs"] == 1
    settled = invoke(tmp_path, "batch", "resume", *scope, "--max-result-rows", "1")
    assert settled["run_status"] == "completed"
    assert receipt.read_bytes() == original_receipt
    assert_one_create(service)
    assert [path for method, path in service.events() if method == "GET"].count(
        job + "/results"
    ) == 2
    assert {path for method, path in service.events() if method == "GET"} == {
        job,
        job + "/results",
    }
    report = cli(tmp_path, "results", "provenance", *scope[:-2], mode="closed")
    manifest = Path(report["data"]["manifest_path"])
    files = [
        manifest,
        *(
            run / row["artifact"]["relative_path"]
            for row in json.loads(manifest.read_bytes())["files"]
        ),
    ]
    for file in files:
        raw = file.read_bytes()
        for field in ("nonce", "key_mac", "item_tag"):
            assert approved[field].encode() not in raw
        assert policy["item"]["path"].encode() not in raw
    for file in tmp_path.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            for key in (KEY, b"synthetic-anthropic-replaced-key"):
                assert (
                    key not in raw
                    and hashlib.sha256(key).hexdigest().encode() not in raw
                )


@pytest.mark.parametrize(
    ("fault", "expected", "creates"),
    [
        ("expire_before_forward", 2, 0),
        ("lost_ack", 3, 1),
    ],
)
def test_installed_haiku_keyring_does_not_resubmit_uncertainty(
    tmp_path: Path,
    fault: str,
    expected: int,
    creates: int,
) -> None:
    service, scope, approval, run, _ = haiku_case(tmp_path)
    invoke(tmp_path, *approval)
    invoke(tmp_path, "batch", "submit", *scope, fault=fault, code=expected)
    before = service.events()
    assert [path for method, path in before if method == "POST"] == [BATCH] * creates
    assert not list((run / "batch/operations").glob("*.json"))
    invoke(tmp_path, "batch", "resume", *scope, code=3)
    invoke(tmp_path, "batch", "submit", *scope, code=1)
    assert service.events() == before
