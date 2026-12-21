#!/usr/bin/env python3
"""Price a verified public-R native Batch usage export with reviewed case rates."""

import argparse
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

_SOURCE = {
    ("openai", "responses"): "openai.responses.usage",
    ("anthropic", "messages"): "anthropic.messages.usage",
}


def _counts(row: dict[str, str], *fields: str) -> tuple[int, ...] | None:
    values = tuple(row[field] for field in fields)
    if any(not value or value == "NA" for value in values):
        return None
    counts = tuple(Decimal(value) for value in values)
    if any(
        not number.is_finite() or number < 0 or number != number.to_integral_value()
        for number in counts
    ):
        raise ValueError("Usage counters must be nonnegative integers.")
    return tuple(int(value) for value in counts)


def _estimate(
    row: dict[str, str], scope: tuple[str, str], rates: dict[str, Decimal]
) -> tuple[Decimal | None, str]:
    counts = _counts(
        row, "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"
    )
    if counts is None:
        return None, "unavailable_counter"
    input_tokens, output_tokens, read_tokens, write_tokens = counts
    version = row.get("usage_semantics_version", row.get("semantics_version"))
    if scope[0] == "openai":
        if version != "2" or read_tokens + write_tokens > input_tokens:
            return None, "unverified_or_inconsistent_counter_semantics"
        uncached = input_tokens - read_tokens - write_tokens
        writes = write_tokens * rates["write_30m"]
    else:
        if version != "1":
            return None, "unverified_or_inconsistent_counter_semantics"
        uncached = input_tokens
        subdivision = _counts(row, "cache_write_5m_tokens", "cache_write_1h_tokens")
        if write_tokens:
            if subdivision is None or sum(subdivision) != write_tokens:
                return None, "unavailable_or_inconsistent_write_classes"
            short, long = subdivision
            writes = short * rates["write_5m"] + long * rates["write_1h"]
        else:
            # Observed subdivisions can be missing when total writes are zero.
            if any(
                (_counts(row, field) or (0,))[0]
                for field in ("cache_write_5m_tokens", "cache_write_1h_tokens")
            ):
                return None, "unavailable_or_inconsistent_write_classes"
            writes = Decimal(0)
    return (
        (
            uncached * rates["input"]
            + output_tokens * rates["output"]
            + read_tokens * rates["read"]
            + writes
        )
        / Decimal(1_000_000),
        "estimated",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usage", type=Path, help="Verified usage CSV for one cut")
    parser.add_argument("output_csv", type=Path, help="New estimates CSV")
    parser.add_argument("--provider", choices=("openai", "anthropic"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rate-date", type=date.fromisoformat, required=True)
    parser.add_argument("--rate-source", required=True, help="Reviewed price reference")
    parser.add_argument(
        "--billing-scope",
        required=True,
        help="Reviewed account/tier/region without credentials",
    )
    for key in ("input", "output", "read", "write-30m", "write-5m", "write-1h"):
        parser.add_argument("--" + key, type=Decimal, help="USD per million tokens")
    args = parser.parse_args()
    endpoint = "responses" if args.provider == "openai" else "messages"
    scope = args.provider, endpoint
    keys = ("input", "output", "read") + (
        ("write_30m",) if args.provider == "openai" else ("write_5m", "write_1h")
    )
    rates = {key: getattr(args, key) for key in keys}
    if any(rate is None or not rate.is_finite() or rate < 0 for rate in rates.values()):
        parser.error(
            "Supply every reviewed, nonnegative rate for this exact billing scope."
        )
    fields: tuple[str, ...] = (
        "run_id",
        "attempt_id",
        "model",
        "cost_status",
        "estimated_amount",
        "currency",
        "pricing_date",
        "pricing_source",
        "billing_scope",
    )
    seen: set[tuple[str, str]] = set()
    runs: set[str] = set()
    cuts: set[str] = set()
    priced: list[dict[str, str]] = []
    try:
        with args.usage.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                identity = row["run_id"], row["attempt_id"]
                if not all(identity) or identity in seen:
                    raise ValueError("Missing or duplicate physical attempt identity.")
                seen.add(identity)
                runs.add(identity[0])
                if "bundle_id" in row:
                    bundle_id = row["bundle_id"]
                    if not bundle_id or bundle_id == "NA":
                        raise ValueError("Missing saved cut identity.")
                    cuts.add(bundle_id)
                source = row["usage_source"]
                amount = None
                status = "unavailable_usage"
                if source and source != "NA":
                    evidence_scope = (
                        row["usage_provider"],
                        row["usage_endpoint"],
                        row["requested_model"],
                    )
                    if source not in ("unknown", _SOURCE[scope]) or evidence_scope != (
                        *scope,
                        args.model,
                    ):
                        raise ValueError(
                            "Attempt usage does not match the reviewed price scope."
                        )
                    if source != "unknown":
                        amount, status = _estimate(row, scope, rates)
                priced.append(
                    dict(
                        run_id=identity[0],
                        attempt_id=identity[1],
                        model=args.model,
                        cost_status=status,
                        estimated_amount="" if amount is None else format(amount, "f"),
                        currency="USD" if amount is not None else "",
                        pricing_date=args.rate_date.isoformat(),
                        pricing_source=args.rate_source,
                        billing_scope=args.billing_scope,
                    )
                )
        if len(runs) > 1 or len(cuts) > 1:
            raise ValueError("Supply one saved cut for one run.")
        with args.output_csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(tuple(row[field] for field in fields) for row in priced)
    except (KeyError, OSError, ValueError, InvalidOperation) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
