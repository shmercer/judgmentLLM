import csv
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/estimate_batch_cache_cost.py"


@pytest.mark.parametrize(
    ("provider", "endpoint", "model", "rate_args", "expected"),
    [
        ("openai", "responses", "gpt-6-luna", ["--write-30m", "3"], "0.000231"),
        (
            "anthropic",
            "messages",
            "claude-sonnet-5-5",
            ["--write-5m", "3", "--write-1h", "4"],
            "0.000371",
        ),
    ],
)
def test_prices_a_verified_usage_csv(
    tmp_path: Path,
    provider: str,
    endpoint: str,
    model: str,
    rate_args: list[str],
    expected: str,
) -> None:
    usage = tmp_path / "usage.csv"
    output = tmp_path / "cost.csv"
    source = 'Synthetic price reference, "Batch"'
    usage.write_text(
        "run_id,attempt_id,usage_source,usage_provider,usage_endpoint,requested_model,"
        "semantics_version,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,"
        "cache_write_5m_tokens,cache_write_1h_tokens\n"
        f"001,007,{provider}.{endpoint}.usage,{provider},{endpoint},{model},2,100,10,40,20,0,20\n"
        "001,010,,,,,,,,,,\n",
        encoding="utf-8",
    )
    subprocess.run(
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
            "2",
            "--output",
            "5",
            "--read",
            "1.025",
            *rate_args,
            "--rate-source",
            source,
            "--billing-scope",
            "synthetic",
        ],
        check=True,
    )
    with output.open(newline="", encoding="utf-8") as stream:
        priced, missing = list(csv.DictReader(stream))
    assert (priced["run_id"], priced["attempt_id"]) == ("001", "007")
    assert priced["pricing_source"] == source
    assert Decimal(priced["estimated_amount"]) == Decimal(expected)
    assert priced["cost_status"] == "estimated"
    assert missing["cost_status"] == "unavailable_usage"
    assert missing["estimated_amount"] == ""
