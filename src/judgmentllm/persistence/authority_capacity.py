"""Capacity admission shared by execution routes using managed authority."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from judgmentllm.persistence.authority import AuthorityBackpressure
from judgmentllm.persistence.models import IntegrityError


def reserve_evidence_capacity(
    database: sqlite3.Connection,
    root: Path,
    run_id: str,
    operation_id: str,
    *,
    byte_limit: int,
    admission_limit: int,
    free_space_floor: int,
) -> None:
    """Reserve capacity in the same checked transaction as a new send intent.

    The caller supplies the conservative storage bound derived from its existing
    capture limits. Admission budgets catalog and journal overhead. No operation
    may use this reservation as a send permit or as proof of acceptance.
    """
    if not database.in_transaction:
        raise IntegrityError(
            "Evidence capacity must be reserved with its submission intent."
        )
    if (
        any(
            type(limit) is not int
            for limit in (byte_limit, admission_limit, free_space_floor)
        )
        or not 0 < byte_limit <= admission_limit <= 2**63 - 1
        or not 0 <= free_space_floor <= 2**63 - 1
    ):
        raise ValueError("Evidence capacity requires bounded integer storage limits.")
    prior = database.execute(
        "SELECT byte_limit FROM authority_reservations WHERE run_id=? AND operation_id=?",
        (run_id, operation_id),
    ).fetchone()
    if prior is not None:
        if prior[0] != byte_limit:
            raise IntegrityError(
                "Existing operation has a different evidence reservation."
            )
        return
    outstanding = database.execute(
        "SELECT coalesce(sum(remaining), 0) FROM authority_reservations"
    ).fetchone()[0]
    if (
        outstanding + byte_limit > admission_limit
        or outstanding + byte_limit + free_space_floor > shutil.disk_usage(root).free
    ):
        raise AuthorityBackpressure(
            "Local run storage is holding new submissions to preserve space for accepted evidence."
        )
    database.execute(
        "INSERT INTO authority_reservations VALUES (?,?,?,?)",
        (run_id, operation_id, byte_limit, byte_limit),
    )


def release_evidence_capacity(
    database: sqlite3.Connection, run_id: str, operation_id: str
) -> None:
    """Release the remainder alongside the caller's verified terminal disposition."""
    if not database.in_transaction:
        raise IntegrityError(
            "Evidence capacity must be released with its terminal disposition."
        )
    database.execute(
        "UPDATE authority_reservations SET remaining=0 WHERE run_id=? AND operation_id=?",
        (run_id, operation_id),
    )
