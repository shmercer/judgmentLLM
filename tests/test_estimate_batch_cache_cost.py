import csv
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/estimate_batch_cache_cost.py"
PRICE_SOURCE = 'Synthetic price reference, "Batch"'
SCOPES = {
    "openai": ("responses", "gpt-6-luna", ["--write-30m", "3"]),
    "anthropic": (
        "messages",
        "claude-haiku-5-5",
        ["--write-5m", "3", "--write-1h", "4"],
    ),
}


def usage_row(provider: str, **changes: str) -> dict[str, str]:
    endpoint, model, _ = SCOPES[provider]
    version_field = (
        "usage_semantics_version" if provider == "openai" else "semantics_version"
    )
    row = {
        "run_id": "001",
        "attempt_id": "007",
        "usage_source": f"{provider}.{endpoint}.usage",
        "usage_provider": provider,
        "usage_endpoint": endpoint,
        "requested_model": model,
        version_field: "2" if provider == "openai" else "1",
        "input_tokens": "100",
        "output_tokens": "10",
        "cache_read_tokens": "40",
        "cache_write_tokens": "20",
        "cache_write_5m_tokens": "",
        "cache_write_1h_tokens": "",
    }
    row.update(changes)
    return row


def run_estimator(
    tmp_path: Path,
    provider: str,
    rows: list[dict[str, str]],
    *,
    input_rate: str = "2",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    usage = tmp_path / "usage.csv"
    output = tmp_path / "cost.csv"
    _, model, rate_args = SCOPES[provider]
    with usage.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(usage),
            str(output),
            "--provider",
            provider,
            "--model",
            model,
            "--rate-date",
            "2026-12-21",
            "--input",
            input_rate,
            "--output",
            "5",
            "--read",
            "1.025",
            *rate_args,
            "--rate-source",
            PRICE_SOURCE,
            "--billing-scope",
            "synthetic",
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )
    return completed, output


def read_estimates(
    completed: subprocess.CompletedProcess[str], output: Path
) -> list[dict[str, str]]:
    assert completed.returncode == 0, completed.stderr
    with output.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("openai", "0.000231"), ("anthropic", "0.000366")],
)
def test_prices_a_verified_usage_csv(
    tmp_path: Path, provider: str, expected: str
) -> None:
    row = usage_row(provider)
    if provider == "anthropic":
        row.update(cache_write_5m_tokens="5", cache_write_1h_tokens="15")
    missing = {"run_id": "001", "attempt_id": "010"}
    priced, unavailable = read_estimates(
        *run_estimator(tmp_path, provider, [row, missing])
    )
    assert (priced["run_id"], priced["attempt_id"]) == ("001", "007")
    assert priced["pricing_source"] == PRICE_SOURCE
    assert priced["pricing_date"] == "2026-12-21"
    assert priced["billing_scope"] == "synthetic"
    assert priced["currency"] == "USD"
    assert Decimal(priced["estimated_amount"]) == Decimal(expected)
    assert priced["cost_status"] == "estimated"
    assert unavailable["attempt_id"] == "010"
    assert unavailable["cost_status"] == "unavailable_usage"
    assert unavailable["estimated_amount"] == ""
    assert unavailable["currency"] == ""


@pytest.mark.parametrize(
    ("total", "short", "long", "status", "amount"),
    [
        ("20", "20", "1", "unavailable_or_inconsistent_write_classes", ""),
        ("20", "5", "10", "unavailable_or_inconsistent_write_classes", ""),
        ("20", "20", "", "unavailable_or_inconsistent_write_classes", ""),
        ("20", "NA", "20", "unavailable_or_inconsistent_write_classes", ""),
        ("0", "3", "", "unavailable_or_inconsistent_write_classes", ""),
        ("0", "", "3", "unavailable_or_inconsistent_write_classes", ""),
        ("0", "0", "NA", "estimated", "0.000291"),
        ("0", "", "", "estimated", "0.000291"),
        ("0", "0", "0", "estimated", "0.000291"),
        ("NA", "0", "0", "unavailable_counter", ""),
    ],
)
def test_messages_prices_observed_ttl_subdivisions_only(
    tmp_path: Path, total: str, short: str, long: str, status: str, amount: str
) -> None:
    row = usage_row(
        "anthropic",
        cache_write_tokens=total,
        cache_write_5m_tokens=short,
        cache_write_1h_tokens=long,
    )
    [estimate] = read_estimates(*run_estimator(tmp_path, "anthropic", [row]))
    assert estimate["cost_status"] == status
    assert estimate["estimated_amount"] == amount


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_distinguishes_unavailable_and_zero_counters(
    tmp_path: Path, provider: str
) -> None:
    zero = usage_row(
        provider,
        input_tokens="0",
        output_tokens="0",
        cache_read_tokens="0",
        cache_write_tokens="0",
    )
    unknown = usage_row(
        provider,
        attempt_id="008",
        usage_source="unknown",
        input_tokens="",
        output_tokens="",
        cache_read_tokens="",
        cache_write_tokens="",
    )
    missing = usage_row(provider, attempt_id="009", cache_read_tokens="")
    literal_na = usage_row(provider, attempt_id="010", cache_write_tokens="NA")
    estimates = read_estimates(
        *run_estimator(tmp_path, provider, [zero, unknown, missing, literal_na])
    )
    assert [row["attempt_id"] for row in estimates] == ["007", "008", "009", "010"]
    assert [row["cost_status"] for row in estimates] == [
        "estimated",
        "unavailable_usage",
        "unavailable_counter",
        "unavailable_counter",
    ]
    assert Decimal(estimates[0]["estimated_amount"]) == 0
    assert all(row["estimated_amount"] == "" for row in estimates[1:])


@pytest.mark.parametrize(
    "changes", [{"usage_semantics_version": "1"}, {"cache_read_tokens": "90"}]
)
def test_openai_does_not_price_unverified_or_overlapping_counts(
    tmp_path: Path, changes: dict[str, str]
) -> None:
    [estimate] = read_estimates(
        *run_estimator(tmp_path, "openai", [usage_row("openai", **changes)])
    )
    assert estimate["cost_status"] == "unverified_or_inconsistent_counter_semantics"
    assert estimate["estimated_amount"] == ""


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({}, "Missing or duplicate physical attempt identity."),
        ({"attempt_id": "008", "run_id": "002"}, "Supply one saved cut for one run."),
        (
            {"attempt_id": "008", "requested_model": "claude-sonnet-5-5"},
            "Attempt usage does not match the reviewed price scope.",
        ),
        (
            {"attempt_id": "008", "usage_endpoint": "responses"},
            "Attempt usage does not match the reviewed price scope.",
        ),
        (
            {
                "attempt_id": "008",
                "usage_provider": "openai",
                "usage_source": "unknown",
            },
            "Attempt usage does not match the reviewed price scope.",
        ),
        (
            {"attempt_id": "008", "usage_source": "openai.responses.usage"},
            "Attempt usage does not match the reviewed price scope.",
        ),
    ],
)
def test_invalid_usage_does_not_publish_costs(
    tmp_path: Path, changes: dict[str, str], message: str
) -> None:
    completed, output = run_estimator(
        tmp_path,
        "anthropic",
        [usage_row("anthropic"), usage_row("anthropic", **changes)],
    )
    assert completed.returncode == 2
    assert message in completed.stderr
    assert not output.exists()


@pytest.mark.parametrize("input_rate", ["-1", "NaN"])
def test_requires_nonnegative_finite_reviewed_rates(
    tmp_path: Path, input_rate: str
) -> None:
    completed, output = run_estimator(
        tmp_path, "openai", [usage_row("openai")], input_rate=input_rate
    )
    assert completed.returncode == 2
    assert (
        "Supply every reviewed, nonnegative rate for this exact billing scope."
        in completed.stderr
    )
    assert not output.exists()


@pytest.mark.parametrize("version", ["", "2", "NA"])
def test_messages_leaves_unknown_counter_semantics_unpriced(
    tmp_path: Path, version: str
) -> None:
    row = usage_row("anthropic", semantics_version=version, cache_write_tokens="0")
    (result,) = read_estimates(*run_estimator(tmp_path, "anthropic", [row]))
    assert result["cost_status"] == "unverified_or_inconsistent_counter_semantics"
    assert result["estimated_amount"] == ""


@pytest.mark.parametrize("second_cut", ["different-verified-cut", "", "NA"])
def test_available_saved_cut_identity_must_be_complete_and_unique(
    tmp_path: Path, second_cut: str
) -> None:
    first = usage_row("openai", bundle_id="verified-cut")
    second = usage_row("openai", bundle_id=second_cut, attempt_id="008")
    completed, output = run_estimator(tmp_path, "openai", [first, second])
    assert completed.returncode == 2
    assert "saved cut" in completed.stderr
    assert not output.exists()
