"""Version-one SQLite schema and atomic, checksummed initialization.

This module contains persistence only. Reserved source/batch/export tables have
no ingestion, provider, scheduling, or lifecycle service implementation.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3

from judgmentllm.persistence.models import TRANSITIONS, SchemaVersionError, utc_now

SCHEMA_VERSION = 4
AUTHORITY_SCHEMA_VERSION = 6


def _choices(values: tuple[str, ...] | list[str]) -> str:
    return ",".join(f"'{value}'" for value in values)


def _states(entity: str) -> str:
    return _choices(list(TRANSITIONS[entity]))


def _hash(column: str) -> str:
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"


_TABLES = (
    """CREATE TABLE schema_migrations (
        version INTEGER PRIMARY KEY CHECK(version > 0),
        name TEXT NOT NULL,
        checksum TEXT NOT NULL,
        schema_sha256 TEXT NOT NULL,
        applied_at TEXT NOT NULL
    )""",
    f"""CREATE TABLE runs (
        run_id TEXT PRIMARY KEY NOT NULL,
        task_kind TEXT NOT NULL CHECK(task_kind IN ('rubric','pairwise')),
        provider TEXT NOT NULL, endpoint TEXT NOT NULL, model TEXT NOT NULL,
        capture TEXT NOT NULL CHECK(capture IN ('full','minimal')),
        state TEXT NOT NULL DEFAULT 'created' CHECK(state IN ({_states("run")})),
        manifest_sha256 TEXT CHECK({_hash("manifest_sha256")}),
        created_at TEXT NOT NULL,
        owner_token TEXT, owner_pid INTEGER CHECK(owner_pid > 0), owner_host TEXT,
        owner_acquired_at TEXT, owner_heartbeat_at TEXT, checkpoint TEXT,
        CHECK((owner_token IS NULL AND owner_pid IS NULL AND owner_host IS NULL
          AND owner_acquired_at IS NULL AND owner_heartbeat_at IS NULL)
          OR (owner_token IS NOT NULL AND owner_pid IS NOT NULL AND owner_host IS NOT NULL
          AND owner_acquired_at IS NOT NULL AND owner_heartbeat_at IS NOT NULL)),
        CHECK(state='created' OR manifest_sha256 IS NOT NULL OR state IN ('failed','cancelled')),
        FOREIGN KEY(run_id, manifest_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    f"""CREATE TABLE artifacts (
        run_id TEXT NOT NULL, sha256 TEXT NOT NULL CHECK({_hash("sha256")}),
        byte_length INTEGER NOT NULL CHECK(byte_length >= 0),
        media_type TEXT NOT NULL, relative_path TEXT,
        PRIMARY KEY(run_id, sha256),
        FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    f"""CREATE TABLE sources (
        run_id TEXT NOT NULL, source_id TEXT NOT NULL, role TEXT NOT NULL,
        ordinal INTEGER NOT NULL CHECK(ordinal >= 0), original_location TEXT NOT NULL,
        raw_sha256 TEXT NOT NULL CHECK({_hash("raw_sha256")}),
        byte_length INTEGER NOT NULL CHECK(byte_length >= 0),
        canonical_sha256 TEXT CHECK({_hash("canonical_sha256")}),
        format TEXT NOT NULL, snapshot_sha256 TEXT, generation_json TEXT,
        PRIMARY KEY(run_id, source_id), UNIQUE(run_id, role, ordinal),
        FOREIGN KEY(run_id) REFERENCES runs(run_id),
        FOREIGN KEY(run_id, snapshot_sha256) REFERENCES artifacts(run_id, sha256),
        CHECK(generation_json IS NULL OR json_valid(generation_json))
    )""",
    f"""CREATE TABLE input_records (
        run_id TEXT NOT NULL, record_kind TEXT NOT NULL CHECK(record_kind IN ('response','pair')),
        record_id TEXT NOT NULL, source_id TEXT NOT NULL,
        ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
        record_sha256 TEXT NOT NULL CHECK({_hash("record_sha256")}),
        byte_offset INTEGER NOT NULL CHECK(byte_offset >= 0),
        byte_length INTEGER NOT NULL CHECK(byte_length >= 0),
        structural_json TEXT NOT NULL CHECK(json_valid(structural_json)),
        snapshot_sha256 TEXT,
        PRIMARY KEY(run_id, record_kind, record_id), UNIQUE(run_id, source_id, ordinal),
        FOREIGN KEY(run_id, source_id) REFERENCES sources(run_id, source_id),
        FOREIGN KEY(run_id, snapshot_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    f"""CREATE TABLE tasks (
        run_id TEXT NOT NULL, task_id TEXT NOT NULL, trait_id TEXT NOT NULL,
        item_id TEXT, pair_uid TEXT, pair_id TEXT,
        scheduling_ordinal INTEGER NOT NULL CHECK(scheduling_ordinal >= 0),
        state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ({_states("task")})),
        PRIMARY KEY(run_id, task_id), UNIQUE(run_id, scheduling_ordinal),
        CHECK((item_id IS NOT NULL AND pair_uid IS NULL AND pair_id IS NULL)
          OR (item_id IS NULL AND pair_uid IS NOT NULL AND pair_id IS NOT NULL)),
        FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    f"""CREATE TABLE requests (
        run_id TEXT NOT NULL, request_uid TEXT NOT NULL,
        scheduling_ordinal INTEGER NOT NULL CHECK(scheduling_ordinal >= 0),
        dependency_sha256 TEXT NOT NULL CHECK({_hash("dependency_sha256")}),
        state TEXT NOT NULL DEFAULT 'planned' CHECK(state IN ({_states("request")})),
        membership_sealed INTEGER NOT NULL DEFAULT 0 CHECK(membership_sealed IN (0,1)),
        PRIMARY KEY(run_id, request_uid), UNIQUE(run_id, scheduling_ordinal),
        FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    f"""CREATE TABLE retry_operations (
        run_id TEXT NOT NULL, operation_id TEXT NOT NULL,
        selector_sha256 TEXT NOT NULL CHECK({_hash("selector_sha256")}),
        allow_completed INTEGER NOT NULL CHECK(allow_completed IN (0,1)),
        created_at TEXT NOT NULL,
        PRIMARY KEY(run_id, operation_id), FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    f"""CREATE TABLE attempts (
        run_id TEXT NOT NULL, attempt_id TEXT NOT NULL, request_uid TEXT NOT NULL,
        attempt_number INTEGER NOT NULL CHECK(attempt_number >= 1),
        prompt_sha256 TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
        membership_sha256 TEXT NOT NULL CHECK({_hash("membership_sha256")}),
        authorization_id TEXT,
        state TEXT NOT NULL DEFAULT 'prepared' CHECK(state IN ({_states("attempt")})),
        next_eligible_at TEXT,
        input_tokens INTEGER CHECK(input_tokens >= 0),
        output_tokens INTEGER CHECK(output_tokens >= 0),
        cache_read_tokens INTEGER CHECK(cache_read_tokens >= 0),
        cache_write_tokens INTEGER CHECK(cache_write_tokens >= 0),
        membership_sealed INTEGER NOT NULL DEFAULT 0 CHECK(membership_sealed IN (0,1)),
        PRIMARY KEY(run_id, attempt_id), UNIQUE(run_id, request_uid, attempt_number),
        UNIQUE(run_id, attempt_id, request_uid),
        FOREIGN KEY(run_id, request_uid) REFERENCES requests(run_id, request_uid),
        FOREIGN KEY(run_id, prompt_sha256) REFERENCES artifacts(run_id, sha256),
        FOREIGN KEY(run_id, payload_sha256) REFERENCES artifacts(run_id, sha256),
        FOREIGN KEY(run_id, authorization_id) REFERENCES retry_operations(run_id, operation_id)
    )""",
    """CREATE TABLE attempt_tasks (
        run_id TEXT NOT NULL, attempt_id TEXT NOT NULL, request_uid TEXT NOT NULL,
        task_id TEXT NOT NULL, position INTEGER NOT NULL CHECK(position >= 0),
        PRIMARY KEY(run_id, attempt_id, task_id), UNIQUE(run_id, attempt_id, position),
        FOREIGN KEY(run_id, attempt_id, request_uid)
          REFERENCES attempts(run_id, attempt_id, request_uid),
        FOREIGN KEY(run_id, request_uid, task_id)
          REFERENCES request_tasks(run_id, request_uid, task_id)
    )""",
    """CREATE TABLE request_tasks (
        run_id TEXT NOT NULL, request_uid TEXT NOT NULL, task_id TEXT NOT NULL,
        position INTEGER NOT NULL CHECK(position >= 0),
        PRIMARY KEY(run_id, request_uid, task_id), UNIQUE(run_id, request_uid, position),
        FOREIGN KEY(run_id, request_uid) REFERENCES requests(run_id, request_uid),
        FOREIGN KEY(run_id, task_id) REFERENCES tasks(run_id, task_id)
    )""",
    f"""CREATE TABLE batches (
        run_id TEXT NOT NULL, batch_uid TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'prepared',
        provider TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode='batch_native'),
        membership_sha256 TEXT NOT NULL CHECK({_hash("membership_sha256")}),
        remote_id TEXT, created_at TEXT NOT NULL,
        PRIMARY KEY(run_id, batch_uid), FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    """CREATE TABLE batch_members (
        run_id TEXT NOT NULL, batch_uid TEXT NOT NULL, attempt_id TEXT NOT NULL,
        position INTEGER NOT NULL CHECK(position >= 0),
        PRIMARY KEY(run_id, batch_uid, attempt_id), UNIQUE(run_id, batch_uid, position),
        UNIQUE(run_id, attempt_id),
        FOREIGN KEY(run_id, batch_uid) REFERENCES batches(run_id, batch_uid),
        FOREIGN KEY(run_id, attempt_id) REFERENCES attempts(run_id, attempt_id)
    )""",
    f"""CREATE TABLE submissions (
        run_id TEXT NOT NULL, submission_id TEXT NOT NULL,
        correlation_id TEXT NOT NULL UNIQUE,
        attempt_id TEXT, batch_uid TEXT, payload_sha256 TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'prepared' CHECK(state IN ({_states("submission")})),
        certainty TEXT NOT NULL DEFAULT 'not_started'
          CHECK(certainty IN ('not_started','not_submitted','unknown','accepted')),
        remote_id TEXT,
        PRIMARY KEY(run_id, submission_id), UNIQUE(run_id, attempt_id),
        UNIQUE(run_id, batch_uid), UNIQUE(run_id, submission_id, attempt_id),
        CHECK((attempt_id IS NULL) != (batch_uid IS NULL)),
        CHECK((state='prepared' AND certainty='not_started' AND remote_id IS NULL)
          OR (state='submitting' AND certainty='unknown')
          OR (state='acknowledged' AND certainty='accepted')
          OR (state='confirmed_not_submitted' AND certainty='not_submitted' AND remote_id IS NULL)
          OR (state='uncertain' AND certainty IN ('unknown','accepted'))
          OR (state='resolved' AND certainty IN ('not_submitted','accepted'))),
        FOREIGN KEY(run_id, attempt_id) REFERENCES attempts(run_id, attempt_id),
        FOREIGN KEY(run_id, batch_uid) REFERENCES batches(run_id, batch_uid),
        FOREIGN KEY(run_id, payload_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    """CREATE TABLE observations (
        run_id TEXT NOT NULL, observation_id TEXT NOT NULL, submission_id TEXT NOT NULL,
        attempt_id TEXT NOT NULL, observation_key TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('response','refusal','provider_error','confirmed_cancellation')),
        raw_sha256 TEXT, received_at TEXT NOT NULL,
        PRIMARY KEY(run_id, observation_id), UNIQUE(run_id, submission_id, observation_key),
        UNIQUE(run_id, observation_id, attempt_id),
        FOREIGN KEY(run_id, submission_id, attempt_id)
          REFERENCES submissions(run_id, submission_id, attempt_id),
        FOREIGN KEY(run_id, raw_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    """CREATE TABLE events (
        event_seq INTEGER PRIMARY KEY CHECK(event_seq >= 1), run_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('created','transition','manifest_sealed',
          'artifact_registered','observation_recorded','result_recorded','failure_recorded',
          'retry_authorized','owner_acquired','owner_recovered','owner_released')),
        entity_kind TEXT NOT NULL CHECK(entity_kind IN ('run','request','task','attempt',
          'submission','artifact','observation','result','retry')),
        entity_id TEXT NOT NULL, previous_state TEXT, new_state TEXT,
        occurred_at TEXT NOT NULL, owner_token TEXT,
        UNIQUE(run_id, event_seq), FOREIGN KEY(run_id) REFERENCES runs(run_id)
    )""",
    """CREATE TABLE submission_failures (
        run_id TEXT NOT NULL, attempt_id TEXT NOT NULL, submission_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('transport_not_submitted','confirmed_cancellation')),
        event_seq INTEGER NOT NULL,
        PRIMARY KEY(run_id, attempt_id), UNIQUE(run_id, attempt_id, submission_id),
        FOREIGN KEY(run_id, submission_id, attempt_id)
          REFERENCES submissions(run_id, submission_id, attempt_id),
        FOREIGN KEY(run_id, event_seq) REFERENCES events(run_id, event_seq)
    )""",
    f"""CREATE TABLE results (
        result_seq INTEGER PRIMARY KEY CHECK(result_seq >= 1), run_id TEXT NOT NULL, task_id TEXT NOT NULL,
        request_uid TEXT NOT NULL, attempt_id TEXT NOT NULL, observation_id TEXT,
        failure_submission_id TEXT,
        status TEXT NOT NULL CHECK(status IN ('complete','invalid','refused','errored','cancelled')),
        record_json TEXT NOT NULL CHECK(json_valid(record_json) AND json_type(record_json)='object'),
        record_sha256 TEXT NOT NULL CHECK({_hash("record_sha256")}),
        UNIQUE(run_id, task_id, attempt_id),
        CHECK((observation_id IS NULL) != (failure_submission_id IS NULL)),
        FOREIGN KEY(run_id, attempt_id, task_id) REFERENCES attempt_tasks(run_id, attempt_id, task_id),
        FOREIGN KEY(run_id, observation_id, attempt_id)
          REFERENCES observations(run_id, observation_id, attempt_id),
        FOREIGN KEY(run_id, attempt_id, failure_submission_id)
          REFERENCES submission_failures(run_id, attempt_id, submission_id)
    )""",
    """CREATE TABLE exports (
        run_id TEXT NOT NULL, export_id TEXT NOT NULL,
        format TEXT NOT NULL CHECK(format IN ('jsonl','csv')),
        view TEXT NOT NULL CHECK(view IN ('canonical','r')),
        result_high_water_mark INTEGER NOT NULL CHECK(result_high_water_mark >= 0),
        row_count INTEGER NOT NULL CHECK(row_count >= 0), artifact_sha256 TEXT,
        state TEXT NOT NULL CHECK(state IN ('preparing','published')),
        created_at TEXT NOT NULL,
        PRIMARY KEY(run_id, export_id), FOREIGN KEY(run_id) REFERENCES runs(run_id),
        FOREIGN KEY(run_id, artifact_sha256) REFERENCES artifacts(run_id, sha256),
        CHECK(state!='published' OR artifact_sha256 IS NOT NULL)
    )""",
)


def _index(table: str, suffix: str, columns: str) -> str:
    return f"CREATE INDEX idx_{table}_{suffix} ON {table} ({columns})"


_INDEXES = (
    _index("runs", "state_time", "state, created_at"),
    _index("runs", "pagination", "created_at, run_id"),
    _index("artifacts", "retention", "run_id, relative_path"),
    _index("input_records", "ordered", "run_id, source_id, ordinal"),
    _index("tasks", "state", "run_id, state, scheduling_ordinal"),
    _index("tasks", "item", "run_id, item_id"),
    _index("tasks", "pair", "run_id, pair_uid"),
    _index("requests", "state", "run_id, state, scheduling_ordinal"),
    _index("request_tasks", "task", "run_id, task_id"),
    _index("attempts", "eligible", "run_id, state, next_eligible_at"),
    _index("attempt_tasks", "task", "run_id, task_id"),
    _index("batches", "state", "run_id, state"),
    _index("submissions", "state", "run_id, state"),
    _index("submissions", "remote", "run_id, remote_id"),
    _index("observations", "attempt", "run_id, attempt_id"),
    _index("results", "run_order", "run_id, result_seq"),
    _index("results", "task_history", "run_id, task_id, result_seq"),
    _index("exports", "time", "run_id, created_at"),
    _index("events", "run_order", "run_id, event_seq"),
    _index("events", "entity", "run_id, entity_kind, entity_id, event_seq"),
)


def _guard(name: str, operation: str, table: str, condition: str = "1") -> str:
    return f"""CREATE TRIGGER {name} BEFORE {operation} ON {table}
        WHEN {condition} BEGIN SELECT RAISE(ABORT, 'immutable persistence record'); END"""


def _immutable_columns(table: str, columns: tuple[str, ...]) -> str:
    condition = " OR ".join(f"OLD.{column} IS NOT NEW.{column}" for column in columns)
    return _guard(f"{table}_identity", "UPDATE", table, condition)


def _transition_trigger(entity: str, table: str) -> str:
    allowed = " OR ".join(
        f"(OLD.state='{previous}' AND NEW.state IN ({_choices(list(targets))}))"
        for previous, targets in TRANSITIONS[entity].items()
        if targets
    )
    return f"""CREATE TRIGGER {table}_state BEFORE UPDATE OF state ON {table}
        WHEN OLD.state IS NOT NEW.state AND NOT ({allowed})
        BEGIN SELECT RAISE(ABORT, 'invalid state transition'); END"""


def _no_replace(table: str, keys: tuple[tuple[str, ...], ...]) -> str:
    conditions = " OR ".join(
        "(" + " AND ".join(f"{column}=NEW.{column}" for column in key) + ")"
        for key in keys
    )
    return _guard(
        f"{table}_no_replace",
        "INSERT",
        table,
        f"EXISTS(SELECT 1 FROM {table} WHERE {conditions})",
    )


_UNIQUE_IDENTITIES = {
    "schema_migrations": (("version",),),
    "runs": (("run_id",),),
    "artifacts": (("run_id", "sha256"),),
    "sources": (("run_id", "source_id"), ("run_id", "role", "ordinal")),
    "input_records": (
        ("run_id", "record_kind", "record_id"),
        ("run_id", "source_id", "ordinal"),
    ),
    "tasks": (("run_id", "task_id"), ("run_id", "scheduling_ordinal")),
    "requests": (("run_id", "request_uid"), ("run_id", "scheduling_ordinal")),
    "request_tasks": (
        ("run_id", "request_uid", "task_id"),
        ("run_id", "request_uid", "position"),
    ),
    "attempts": (("run_id", "attempt_id"), ("run_id", "request_uid", "attempt_number")),
    "attempt_tasks": (
        ("run_id", "attempt_id", "task_id"),
        ("run_id", "attempt_id", "position"),
    ),
    "retry_operations": (("run_id", "operation_id"),),
    "batches": (("run_id", "batch_uid"),),
    "batch_members": (
        ("run_id", "batch_uid", "attempt_id"),
        ("run_id", "attempt_id"),
        ("run_id", "batch_uid", "position"),
    ),
    "submissions": (
        ("run_id", "submission_id"),
        ("correlation_id",),
        ("run_id", "attempt_id"),
        ("run_id", "batch_uid"),
    ),
    "observations": (
        ("run_id", "observation_id"),
        ("run_id", "submission_id", "observation_key"),
    ),
    "submission_failures": (("run_id", "attempt_id"),),
    "results": (("result_seq",), ("run_id", "task_id", "attempt_id")),
    "events": (("event_seq",),),
    "exports": (("run_id", "export_id"),),
}


_APPEND_ONLY = (
    "schema_migrations",
    "artifacts",
    "input_records",
    "request_tasks",
    "attempt_tasks",
    "observations",
    "submission_failures",
    "results",
    "retry_operations",
    "events",
    "batch_members",
)
_TRIGGERS: tuple[str, ...] = (
    *(_no_replace(table, keys) for table, keys in _UNIQUE_IDENTITIES.items()),
    *(_guard(f"{table}_no_update", "UPDATE", table) for table in _APPEND_ONLY),
    *(_guard(f"{table}_no_delete", "DELETE", table) for table in _APPEND_ONLY),
    *(
        _guard(f"{table}_no_delete", "DELETE", table)
        for table in ("runs", "tasks", "requests", "attempts", "submissions", "batches")
    ),
    *(
        _transition_trigger(entity, table)
        for entity, table in (
            ("run", "runs"),
            ("task", "tasks"),
            ("request", "requests"),
            ("attempt", "attempts"),
            ("submission", "submissions"),
        )
    ),
    _immutable_columns(
        "runs",
        (
            "run_id",
            "task_kind",
            "provider",
            "endpoint",
            "model",
            "capture",
            "created_at",
        ),
    ),
    _immutable_columns(
        "tasks",
        (
            "run_id",
            "task_id",
            "trait_id",
            "item_id",
            "pair_uid",
            "pair_id",
            "scheduling_ordinal",
        ),
    ),
    _immutable_columns(
        "requests", ("run_id", "request_uid", "scheduling_ordinal", "dependency_sha256")
    ),
    _immutable_columns(
        "attempts",
        (
            "run_id",
            "attempt_id",
            "request_uid",
            "attempt_number",
            "prompt_sha256",
            "payload_sha256",
            "membership_sha256",
            "authorization_id",
        ),
    ),
    _immutable_columns(
        "submissions",
        (
            "run_id",
            "submission_id",
            "correlation_id",
            "attempt_id",
            "batch_uid",
            "payload_sha256",
        ),
    ),
    _immutable_columns(
        "batches",
        ("run_id", "batch_uid", "provider", "mode", "membership_sha256", "created_at"),
    ),
    _guard(
        "runs_manifest_immutable",
        "UPDATE",
        "runs",
        "OLD.manifest_sha256 IS NOT NULL AND OLD.manifest_sha256 IS NOT NEW.manifest_sha256",
    ),
    _guard(
        "submissions_remote_immutable",
        "UPDATE",
        "submissions",
        "OLD.remote_id IS NOT NULL AND OLD.remote_id IS NOT NEW.remote_id",
    ),
    _guard(
        "submissions_acceptance_immutable",
        "UPDATE",
        "submissions",
        "OLD.certainty='accepted' AND NEW.certainty!='accepted'",
    ),
    """CREATE TRIGGER runs_manifest_seal BEFORE UPDATE OF manifest_sha256 ON runs
        WHEN OLD.manifest_sha256 IS NULL AND NEW.manifest_sha256 IS NOT NULL
          AND (NEW.state!='submitted' OR NOT EXISTS(SELECT 1 FROM artifacts a
            WHERE a.run_id=NEW.run_id AND a.sha256=NEW.manifest_sha256 AND a.relative_path IS NOT NULL))
        BEGIN SELECT RAISE(ABORT, 'manifest requires retained artifact and submitted state'); END""",
    """CREATE TRIGGER runs_insert_created BEFORE INSERT ON runs
        WHEN NEW.state!='created' OR NEW.manifest_sha256 IS NOT NULL
        BEGIN SELECT RAISE(ABORT, 'run must begin created without a manifest'); END""",
    _guard("tasks_insert_pending", "INSERT", "tasks", "NEW.state!='pending'"),
    """CREATE TRIGGER tasks_match_run BEFORE INSERT ON tasks
        WHEN EXISTS(SELECT 1 FROM runs WHERE run_id=NEW.run_id AND
          ((task_kind='rubric' AND NEW.item_id IS NULL) OR (task_kind='pairwise' AND NEW.pair_uid IS NULL)))
        BEGIN SELECT RAISE(ABORT, 'task target differs from run kind'); END""",
    _guard(
        "requests_insert_planned",
        "INSERT",
        "requests",
        "NEW.state!='planned' OR NEW.membership_sealed!=0",
    ),
    _guard(
        "attempts_insert_prepared",
        "INSERT",
        "attempts",
        "NEW.state!='prepared' OR NEW.membership_sealed!=0",
    ),
    """CREATE TRIGGER attempts_cancellation_evidence BEFORE UPDATE OF state ON attempts
        WHEN NEW.state='cancelled' AND OLD.state IN ('submitting','acknowledged','uncertain')
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.run_id=NEW.run_id
            AND s.attempt_id=NEW.attempt_id AND s.state='resolved'
            AND s.certainty IN ('accepted','not_submitted'))
        BEGIN SELECT RAISE(ABORT, 'attempt cancellation needs conclusive evidence'); END""",
    """CREATE TRIGGER attempts_error_evidence BEFORE UPDATE OF state ON attempts
        WHEN NEW.state='errored' AND NOT EXISTS(SELECT 1 FROM observations o
          WHERE o.run_id=NEW.run_id AND o.attempt_id=NEW.attempt_id AND o.kind='provider_error')
        BEGIN SELECT RAISE(ABORT, 'attempt error needs provider observation'); END""",
    *(
        _guard(
            f"{table}_cannot_unseal",
            "UPDATE",
            table,
            "OLD.membership_sealed=1 AND NEW.membership_sealed!=1",
        )
        for table in ("requests", "attempts")
    ),
    """CREATE TRIGGER request_tasks_sealed BEFORE INSERT ON request_tasks
        WHEN (SELECT membership_sealed FROM requests
          WHERE run_id=NEW.run_id AND request_uid=NEW.request_uid)=1
        BEGIN SELECT RAISE(ABORT, 'request membership is sealed'); END""",
    """CREATE TRIGGER attempt_tasks_sealed BEFORE INSERT ON attempt_tasks
        WHEN (SELECT membership_sealed FROM attempts
          WHERE run_id=NEW.run_id AND attempt_id=NEW.attempt_id)=1
        BEGIN SELECT RAISE(ABORT, 'attempt membership is sealed'); END""",
    """CREATE TRIGGER requests_seal_nonempty BEFORE UPDATE OF membership_sealed ON requests
        WHEN OLD.membership_sealed=0 AND NEW.membership_sealed=1
          AND NOT EXISTS(SELECT 1 FROM request_tasks WHERE run_id=NEW.run_id AND request_uid=NEW.request_uid)
        BEGIN SELECT RAISE(ABORT, 'request membership is empty'); END""",
    """CREATE TRIGGER attempts_seal_nonempty BEFORE UPDATE OF membership_sealed ON attempts
        WHEN OLD.membership_sealed=0 AND NEW.membership_sealed=1
          AND NOT EXISTS(SELECT 1 FROM attempt_tasks WHERE run_id=NEW.run_id AND attempt_id=NEW.attempt_id)
        BEGIN SELECT RAISE(ABORT, 'attempt membership is empty'); END""",
    """CREATE TRIGGER attempts_require_request BEFORE INSERT ON attempts
        WHEN NOT EXISTS(SELECT 1 FROM requests WHERE run_id=NEW.run_id
          AND request_uid=NEW.request_uid AND membership_sealed=1)
        BEGIN SELECT RAISE(ABORT, 'attempt requires sealed request membership'); END""",
    """CREATE TRIGGER submissions_require_preparation BEFORE INSERT ON submissions
        WHEN NEW.state!='prepared' OR NEW.certainty!='not_started' OR
          (NEW.attempt_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM attempts a
            JOIN runs r ON r.run_id=a.run_id WHERE a.run_id=NEW.run_id
              AND a.attempt_id=NEW.attempt_id AND a.membership_sealed=1
              AND a.payload_sha256=NEW.payload_sha256 AND r.manifest_sha256 IS NOT NULL))
        BEGIN SELECT RAISE(ABORT, 'submission requires immutable prepared work'); END""",
    """CREATE TRIGGER observations_require_acceptance BEFORE INSERT ON observations
        WHEN NOT EXISTS(SELECT 1 FROM submissions s JOIN attempts a
          ON a.run_id=s.run_id AND a.attempt_id=s.attempt_id
          WHERE s.run_id=NEW.run_id AND s.submission_id=NEW.submission_id
            AND s.attempt_id=NEW.attempt_id AND s.state IN ('acknowledged','resolved')
            AND s.certainty='accepted' AND a.state IN ('submitting','acknowledged','response_saved','normalized'))
        BEGIN SELECT RAISE(ABORT, 'observation requires accepted submission'); END""",
    """CREATE TRIGGER failures_require_evidence BEFORE INSERT ON submission_failures
        WHEN NOT EXISTS(SELECT 1 FROM events e JOIN submissions s
          ON s.run_id=NEW.run_id AND s.submission_id=NEW.submission_id
          JOIN attempts a ON a.run_id=s.run_id AND a.attempt_id=s.attempt_id
          WHERE e.run_id=NEW.run_id AND e.event_seq=NEW.event_seq
            AND e.kind='failure_recorded' AND e.entity_kind='attempt' AND e.entity_id=NEW.attempt_id
            AND a.attempt_id=NEW.attempt_id AND (
              (NEW.kind='transport_not_submitted' AND s.state='confirmed_not_submitted'
                AND s.certainty='not_submitted' AND a.state='not_submitted')
              OR (NEW.kind='confirmed_cancellation' AND s.state='resolved' AND a.state='cancelled')))
        BEGIN SELECT RAISE(ABORT, 'submission failure requires conclusive evidence'); END""",
    """CREATE TRIGGER results_identity BEFORE INSERT ON results
        WHEN json_type(NEW.record_json,'$.schema_version') IS NOT 'integer'
          OR json_extract(NEW.record_json,'$.schema_version') IS NOT 1
          OR json_extract(NEW.record_json,'$.run_id') IS NOT NEW.run_id
          OR json_extract(NEW.record_json,'$.task_id') IS NOT NEW.task_id
          OR json_extract(NEW.record_json,'$.request_uid') IS NOT NEW.request_uid
          OR json_extract(NEW.record_json,'$.attempt_id') IS NOT NEW.attempt_id
          OR json_extract(NEW.record_json,'$.status') IS NOT NEW.status
          OR EXISTS(SELECT 1 FROM runs r WHERE r.run_id=NEW.run_id AND (
            (json_extract(NEW.record_json,'$.manifest_sha256') IS NOT NULL AND json_extract(NEW.record_json,'$.manifest_sha256') IS NOT r.manifest_sha256)
            OR (json_extract(NEW.record_json,'$.provider') IS NOT NULL AND json_extract(NEW.record_json,'$.provider') IS NOT r.provider)
            OR (json_extract(NEW.record_json,'$.endpoint') IS NOT NULL AND json_extract(NEW.record_json,'$.endpoint') IS NOT r.endpoint)
            OR (json_extract(NEW.record_json,'$.model') IS NOT NULL AND json_extract(NEW.record_json,'$.model') IS NOT r.model)))
          OR NOT EXISTS(SELECT 1 FROM tasks t JOIN attempt_tasks m
            ON m.run_id=t.run_id AND m.task_id=t.task_id
            WHERE t.run_id=NEW.run_id AND t.task_id=NEW.task_id
              AND m.attempt_id=NEW.attempt_id AND m.request_uid=NEW.request_uid
              AND json_extract(NEW.record_json,'$.trait_id') IS t.trait_id
              AND ((t.item_id IS NOT NULL AND json_extract(NEW.record_json,'$.task_kind')='rubric'
                AND json_extract(NEW.record_json,'$.item_id') IS t.item_id)
              OR (t.pair_uid IS NOT NULL AND json_extract(NEW.record_json,'$.task_kind')='pairwise'
                AND json_extract(NEW.record_json,'$.pair_uid') IS t.pair_uid
                AND json_extract(NEW.record_json,'$.pair_id') IS t.pair_id)))
          OR (NEW.status!='complete' AND (json_extract(NEW.record_json,'$.primary_score') IS NOT NULL
            OR json_extract(NEW.record_json,'$.primary_score_kind') IS NOT NULL))
        BEGIN SELECT RAISE(ABORT, 'normalized result identity is inconsistent'); END""",
    """CREATE TRIGGER results_evidence BEFORE INSERT ON results
        WHEN (NEW.observation_id IS NOT NULL AND NOT EXISTS(
          SELECT 1 FROM observations o JOIN submissions s
            ON s.run_id=o.run_id AND s.submission_id=o.submission_id
          WHERE o.run_id=NEW.run_id AND o.observation_id=NEW.observation_id
            AND o.attempt_id=NEW.attempt_id AND s.state IN ('acknowledged','resolved')
            AND s.certainty='accepted' AND (
              (o.kind='response' AND NEW.status IN ('complete','invalid'))
              OR (o.kind='refusal' AND NEW.status='refused')
              OR (o.kind='provider_error' AND NEW.status='errored')
              OR (o.kind='confirmed_cancellation' AND NEW.status='cancelled'))))
          OR (NEW.failure_submission_id IS NOT NULL AND NOT EXISTS(
            SELECT 1 FROM submission_failures f WHERE f.run_id=NEW.run_id
              AND f.attempt_id=NEW.attempt_id AND f.submission_id=NEW.failure_submission_id
              AND json_extract(NEW.record_json,'$.error_kind') IS f.kind
              AND ((f.kind='transport_not_submitted' AND NEW.status='errored')
                OR (f.kind='confirmed_cancellation' AND NEW.status='cancelled'))))
        BEGIN SELECT RAISE(ABORT, 'normalized result needs established outcome evidence'); END""",
    *(
        _guard(
            f"sources_frozen_{operation.lower()}",
            operation,
            "sources",
            "(SELECT state FROM runs WHERE run_id="
            + ("NEW" if operation == "INSERT" else "OLD")
            + ".run_id)!='created'",
        )
        for operation in ("INSERT", "UPDATE", "DELETE")
    ),
    _guard(
        "input_records_frozen",
        "INSERT",
        "input_records",
        "(SELECT state FROM runs WHERE run_id=NEW.run_id)!='created'",
    ),
    _guard("exports_published_update", "UPDATE", "exports", "OLD.state='published'"),
    _guard("exports_published_delete", "DELETE", "exports", "OLD.state='published'"),
)

_LEGACY_STATEMENTS = (*_TABLES, *_INDEXES, *_TRIGGERS)
LEGACY_SCHEMA_CHECKSUM = hashlib.sha256(
    "\n".join(_LEGACY_STATEMENTS).encode("utf-8")
).hexdigest()

_EVIDENCE_TABLES = (
    f"""CREATE TABLE evidence_receipts (
        run_id TEXT NOT NULL, submission_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
        request_uid TEXT NOT NULL, observation_id TEXT,
        receipt_sha256 TEXT NOT NULL CHECK({_hash("receipt_sha256")}),
        PRIMARY KEY(run_id, submission_id), UNIQUE(run_id, observation_id),
        UNIQUE(run_id, submission_id, observation_id),
        FOREIGN KEY(run_id, submission_id, attempt_id)
          REFERENCES submissions(run_id, submission_id, attempt_id),
        FOREIGN KEY(run_id, attempt_id, request_uid)
          REFERENCES attempts(run_id, attempt_id, request_uid),
        FOREIGN KEY(run_id, observation_id, attempt_id)
          REFERENCES observations(run_id, observation_id, attempt_id),
        FOREIGN KEY(run_id, receipt_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    f"""CREATE TABLE usage_revisions (
        revision_seq INTEGER PRIMARY KEY CHECK(revision_seq>=1),
        run_id TEXT NOT NULL, submission_id TEXT NOT NULL,
        revision_id TEXT NOT NULL, revision_number INTEGER NOT NULL CHECK(revision_number>=0),
        source TEXT NOT NULL CHECK(source IN ('initial','synthetic.authoritative','provider.authoritative')),
        source_version INTEGER NOT NULL CHECK(source_version=1),
        usage_json TEXT NOT NULL CHECK(json_valid(usage_json)),
        usage_sha256 TEXT NOT NULL CHECK({_hash("usage_sha256")}),
        receipt_sha256 TEXT NOT NULL CHECK({_hash("receipt_sha256")}),
        UNIQUE(run_id, submission_id, revision_id),
        UNIQUE(run_id, submission_id, revision_number),
        CHECK((revision_number=0)=(source='initial')),
        FOREIGN KEY(run_id, submission_id) REFERENCES evidence_receipts(run_id, submission_id),
        FOREIGN KEY(run_id, receipt_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
    f"""CREATE TABLE observation_evidence (
        run_id TEXT NOT NULL, observation_id TEXT NOT NULL, submission_id TEXT NOT NULL,
        order_json TEXT NOT NULL CHECK(json_valid(order_json)),
        order_sha256 TEXT NOT NULL CHECK({_hash("order_sha256")}),
        PRIMARY KEY(run_id, observation_id),
        FOREIGN KEY(run_id, observation_id, submission_id) REFERENCES observations(run_id, observation_id, submission_id),
        FOREIGN KEY(run_id, submission_id, observation_id) REFERENCES evidence_receipts(run_id, submission_id, observation_id)
    )""",
    f"""CREATE TABLE reasoning_blocks (
        run_id TEXT NOT NULL, observation_id TEXT NOT NULL,
        block_ordinal INTEGER NOT NULL CHECK(block_ordinal>=0),
        metadata_json TEXT NOT NULL CHECK(json_valid(metadata_json)),
        metadata_sha256 TEXT NOT NULL CHECK({_hash("metadata_sha256")}),
        artifact_sha256 TEXT,
        PRIMARY KEY(run_id, observation_id, block_ordinal),
        FOREIGN KEY(run_id, observation_id) REFERENCES observation_evidence(run_id, observation_id),
        FOREIGN KEY(run_id, artifact_sha256) REFERENCES artifacts(run_id, sha256)
    )""",
)
_EVIDENCE_KEYS = {
    "evidence_receipts": (("run_id", "submission_id"), ("run_id", "observation_id")),
    "usage_revisions": (
        ("revision_seq",),
        ("run_id", "submission_id", "revision_id"),
        ("run_id", "submission_id", "revision_number"),
    ),
    "observation_evidence": (("run_id", "observation_id"),),
    "reasoning_blocks": (("run_id", "observation_id", "block_ordinal"),),
}
_EVIDENCE_TRIGGERS = tuple(
    statement
    for table, keys in _EVIDENCE_KEYS.items()
    for statement in (
        _guard(f"{table}_immutable_update", "UPDATE", table),
        _guard(f"{table}_immutable_delete", "DELETE", table),
        _no_replace(table, keys),
    )
)
_V2_STATEMENTS = (
    *_LEGACY_STATEMENTS,
    *_EVIDENCE_TABLES,
    "CREATE UNIQUE INDEX idx_observations_evidence_link ON observations (run_id, observation_id, submission_id)",
    _index("usage_revisions", "run_revision", "run_id, revision_seq"),
    _index(
        "usage_revisions", "submission_revision", "run_id, submission_id, revision_seq"
    ),
    _index("evidence_receipts", "ordered", "run_id, submission_id"),
    *_EVIDENCE_TRIGGERS,
)
SCHEMA_2_CHECKSUM = hashlib.sha256(
    "\n".join(_V2_STATEMENTS).encode("utf-8")
).hexdigest()

# Source occurrences precede criterion projection; historical pair rows cannot
# represent this identity or enforce member uniqueness independently of packing.
_PRESENTATION_TABLES = (
    f"""CREATE TABLE presentation_inputs (
        run_id TEXT NOT NULL, source_presentation_id TEXT NOT NULL,
        source_id TEXT NOT NULL, ordinal INTEGER NOT NULL CHECK(ordinal>=0),
        byte_offset INTEGER NOT NULL CHECK(byte_offset>=0),
        byte_length INTEGER NOT NULL CHECK(byte_length>0),
        record_sha256 TEXT NOT NULL CHECK({_hash("record_sha256")}),
        structure_json TEXT NOT NULL CHECK(json_valid(structure_json)),
        PRIMARY KEY(run_id,source_presentation_id), UNIQUE(run_id,source_id,ordinal),
        FOREIGN KEY(run_id,source_id) REFERENCES sources(run_id,source_id)
    )""",
    """CREATE TABLE presentation_source_members (
        run_id TEXT NOT NULL, source_presentation_id TEXT NOT NULL,
        source_pair_uid TEXT NOT NULL, trait_id TEXT NOT NULL,
        position INTEGER NOT NULL CHECK(position>=0),
        PRIMARY KEY(run_id,source_pair_uid),
        UNIQUE(run_id,source_presentation_id,position),
        UNIQUE(run_id,source_presentation_id,trait_id),
        FOREIGN KEY(run_id,source_presentation_id)
          REFERENCES presentation_inputs(run_id,source_presentation_id)
    )""",
)
_PRESENTATION_KEYS = {
    "presentation_inputs": (
        ("run_id", "source_presentation_id"),
        ("run_id", "source_id", "ordinal"),
    ),
    "presentation_source_members": (
        ("run_id", "source_pair_uid"),
        ("run_id", "source_presentation_id", "position"),
        ("run_id", "source_presentation_id", "trait_id"),
    ),
}
_PRESENTATION_GUARDS = tuple(
    statement
    for table, keys in _PRESENTATION_KEYS.items()
    for statement in (
        _guard(f"{table}_immutable_update", "UPDATE", table),
        _guard(f"{table}_immutable_delete", "DELETE", table),
        _no_replace(table, keys),
        _guard(
            f"{table}_frozen",
            "INSERT",
            table,
            "(SELECT state FROM runs WHERE run_id=NEW.run_id)!='created' OR (SELECT decisions_version FROM runs WHERE run_id=NEW.run_id) IS NOT 4",
        ),
    )
)
# Schema 2's response-only guard cannot express a named refusal alongside a
# complete sibling. The exception is scoped to a marker fixed at run insertion.
_V2_RESULT_EVIDENCE = next(
    s for s in _V2_STATEMENTS if s.startswith("CREATE TRIGGER results_evidence ")
)
_V3_RESULT_EVIDENCE = _V2_RESULT_EVIDENCE.replace(
    "(o.kind='response' AND NEW.status IN ('complete','invalid'))",
    """(o.kind='response' AND (NEW.status IN ('complete','invalid')
                OR (NEW.status='refused'
                  AND json_extract(NEW.record_json,'$.error_kind')='provider_refusal'
                  AND EXISTS(SELECT 1 FROM runs r WHERE r.run_id=NEW.run_id
                    AND r.decisions_version=4))))""",
)
_V3_STATEMENTS = (
    *(s for s in _V2_STATEMENTS if s != _V2_RESULT_EVIDENCE),
    "ALTER TABLE runs ADD COLUMN decisions_version INTEGER CHECK(decisions_version IS NULL OR decisions_version=4)",
    """CREATE TRIGGER runs_decisions_version_immutable BEFORE UPDATE OF decisions_version ON runs
        WHEN NEW.decisions_version IS NOT OLD.decisions_version
        BEGIN SELECT RAISE(ABORT,'immutable Decisions marker'); END""",
    _V3_RESULT_EVIDENCE,
    *_PRESENTATION_TABLES,
    _index("presentation_inputs", "ordered", "run_id,ordinal"),
    *_PRESENTATION_GUARDS,
)
SCHEMA_3_CHECKSUM = hashlib.sha256(
    "\n".join(_V3_STATEMENTS).encode("utf-8")
).hexdigest()

# A job has many scientific attempts. Only the explicit bridge admits their
# observations; historical direct-submission evidence keeps its original guard.
_BATCH_TABLES = (
    """CREATE TABLE batch_runs (
        run_id TEXT PRIMARY KEY, context_json TEXT NOT NULL CHECK(json_valid(context_json)),
        FOREIGN KEY(run_id) REFERENCES runs(run_id))""",
    """CREATE TABLE batch_preparations (
        run_id TEXT NOT NULL, shard_id TEXT NOT NULL, ordinal INTEGER NOT NULL CHECK(ordinal>=0),
        receipt_sha256 TEXT NOT NULL, record_json TEXT NOT NULL CHECK(json_valid(record_json)),
        PRIMARY KEY(run_id,shard_id), UNIQUE(run_id,ordinal),
        FOREIGN KEY(run_id,shard_id) REFERENCES batches(run_id,batch_uid),
        FOREIGN KEY(run_id,receipt_sha256) REFERENCES artifacts(run_id,sha256))""",
    """CREATE TABLE batch_prepared_members (
        run_id TEXT NOT NULL, shard_id TEXT NOT NULL, member_key TEXT NOT NULL,
        attempt_id TEXT NOT NULL, position INTEGER NOT NULL CHECK(position>=0),
        receipt_sha256 TEXT NOT NULL, record_json TEXT NOT NULL CHECK(json_valid(record_json)),
        PRIMARY KEY(run_id,member_key), UNIQUE(run_id,attempt_id), UNIQUE(run_id,position),
        FOREIGN KEY(run_id,shard_id,attempt_id) REFERENCES batch_members(run_id,batch_uid,attempt_id),
        FOREIGN KEY(run_id,receipt_sha256) REFERENCES artifacts(run_id,sha256))""",
    """CREATE TABLE batch_operations (
        run_id TEXT NOT NULL, logical_id TEXT NOT NULL, instance_id TEXT NOT NULL,
        sequence INTEGER NOT NULL CHECK(sequence BETWEEN 1 AND 3),
        kind TEXT NOT NULL CHECK(kind IN ('upload','create','cancel')),
        shard_id TEXT NOT NULL, intent_sha256 TEXT NOT NULL,
        record_json TEXT NOT NULL CHECK(json_valid(record_json)),
        PRIMARY KEY(run_id,instance_id), UNIQUE(run_id,logical_id,sequence),
        UNIQUE(run_id,shard_id,kind,sequence),
        FOREIGN KEY(run_id,shard_id) REFERENCES batch_preparations(run_id,shard_id),
        FOREIGN KEY(run_id,intent_sha256) REFERENCES artifacts(run_id,sha256))""",
    """CREATE TABLE batch_facts (
        fact_seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('operation','stop','cancel_all','status','cursor','conflict','withheld')),
        entity_id TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
        record_json TEXT NOT NULL CHECK(json_valid(record_json)),
        UNIQUE(run_id,kind,entity_id,receipt_sha256),
        FOREIGN KEY(run_id,receipt_sha256) REFERENCES artifacts(run_id,sha256))""",
    """CREATE TABLE batch_member_receipts (
        run_id TEXT NOT NULL, submission_id TEXT NOT NULL, shard_id TEXT NOT NULL,
        member_key TEXT NOT NULL, attempt_id TEXT NOT NULL, observation_id TEXT NOT NULL,
        observation_key TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
        record_json TEXT NOT NULL CHECK(json_valid(record_json)),
        PRIMARY KEY(run_id,submission_id,member_key), UNIQUE(run_id,attempt_id),
        UNIQUE(run_id,observation_id),
        FOREIGN KEY(run_id,submission_id) REFERENCES submissions(run_id,submission_id),
        FOREIGN KEY(run_id,shard_id,attempt_id) REFERENCES batch_members(run_id,batch_uid,attempt_id),
        FOREIGN KEY(run_id,member_key) REFERENCES batch_prepared_members(run_id,member_key),
        FOREIGN KEY(run_id,receipt_sha256) REFERENCES artifacts(run_id,sha256))""",
)
_BATCH_KEYS = {
    "batch_runs": (("run_id",),),
    "batch_preparations": (("run_id", "shard_id"), ("run_id", "ordinal")),
    "batch_prepared_members": (
        ("run_id", "member_key"),
        ("run_id", "attempt_id"),
        ("run_id", "position"),
    ),
    "batch_operations": (
        ("run_id", "instance_id"),
        ("run_id", "logical_id", "sequence"),
    ),
    "batch_facts": (("fact_seq",), ("run_id", "kind", "entity_id", "receipt_sha256")),
    "batch_member_receipts": (
        ("run_id", "submission_id", "member_key"),
        ("run_id", "attempt_id"),
        ("run_id", "observation_id"),
    ),
}
_V4_BASE = tuple(
    s.replace(
        "UNIQUE(run_id, batch_uid), UNIQUE(run_id, submission_id, attempt_id)",
        "UNIQUE(run_id, submission_id, attempt_id)",
    )
    if s.startswith("CREATE TABLE submissions ")
    else s.replace(
        "FOREIGN KEY(run_id, submission_id, attempt_id)\n          REFERENCES submissions(run_id, submission_id, attempt_id)",
        "FOREIGN KEY(run_id, submission_id) REFERENCES submissions(run_id, submission_id)",
    )
    if s.startswith("CREATE TABLE observations ")
    else s
    for s in _V3_STATEMENTS
    if not s.startswith("CREATE TRIGGER observations_require_acceptance ")
    and not s.startswith("CREATE TRIGGER submissions_no_replace ")
)
_STATEMENTS = (
    *_V4_BASE,
    *_BATCH_TABLES,
    "CREATE UNIQUE INDEX idx_batch_active_create ON submissions(run_id,batch_uid) WHERE batch_uid IS NOT NULL AND certainty!='not_submitted'",
    _index("batch_facts", "ordered", "run_id,kind,entity_id,fact_seq"),
    _index("batch_operations", "ordered", "run_id,logical_id,sequence"),
    *(
        statement
        for table, keys in _BATCH_KEYS.items()
        for statement in (
            _guard(f"{table}_immutable_update", "UPDATE", table),
            _guard(f"{table}_immutable_delete", "DELETE", table),
            _no_replace(table, keys),
        )
    ),
    _no_replace(
        "submissions",
        (("run_id", "submission_id"), ("correlation_id",), ("run_id", "attempt_id")),
    ),
    """CREATE TRIGGER batch_members_prepared BEFORE INSERT ON batch_prepared_members
        WHEN ((SELECT state FROM runs WHERE run_id=NEW.run_id)!='created'
          AND NOT EXISTS(SELECT 1 FROM attempts a JOIN retry_operations r
            ON r.run_id=a.run_id AND r.operation_id=a.authorization_id
            WHERE a.run_id=NEW.run_id AND a.attempt_id=NEW.attempt_id AND a.attempt_number>1))
          OR EXISTS(SELECT 1 FROM batch_facts WHERE run_id=NEW.run_id AND kind='stop')
          OR NOT EXISTS(SELECT 1 FROM batch_runs WHERE run_id=NEW.run_id)
        BEGIN SELECT RAISE(ABORT,'batch membership must precede sealing'); END""",
    """CREATE TRIGGER batch_bridge_acceptance BEFORE INSERT ON batch_member_receipts
        WHEN json_extract(NEW.record_json,'$.identity.run_id') IS NOT NEW.run_id
          OR json_extract(NEW.record_json,'$.identity.submission_id') IS NOT NEW.submission_id
          OR json_extract(NEW.record_json,'$.identity.attempt_id') IS NOT NEW.attempt_id
          OR json_extract(NEW.record_json,'$.identity.observation_id') IS NOT NEW.observation_id
          OR json_extract(NEW.record_json,'$.member_key') IS NOT NEW.member_key
          OR json_extract(NEW.record_json,'$.observation_key') IS NOT NEW.observation_key
          OR NOT EXISTS(SELECT 1 FROM submissions s JOIN batch_prepared_members m
          ON m.run_id=s.run_id AND m.shard_id=s.batch_uid
          WHERE s.run_id=NEW.run_id AND s.submission_id=NEW.submission_id
            AND s.batch_uid=NEW.shard_id AND s.certainty='accepted'
            AND s.state IN ('acknowledged','resolved')
            AND m.member_key=NEW.member_key AND m.attempt_id=NEW.attempt_id)
        BEGIN SELECT RAISE(ABORT,'batch member requires exact accepted job'); END""",
    """CREATE TRIGGER observations_require_acceptance BEFORE INSERT ON observations
        WHEN NOT EXISTS(SELECT 1 FROM submissions s JOIN attempts a
          ON a.run_id=s.run_id AND a.attempt_id=s.attempt_id
          WHERE s.run_id=NEW.run_id AND s.submission_id=NEW.submission_id
            AND s.attempt_id=NEW.attempt_id AND s.state IN ('acknowledged','resolved')
            AND s.certainty='accepted' AND a.state IN ('submitting','acknowledged','response_saved','normalized'))
        AND NOT EXISTS(SELECT 1 FROM batch_member_receipts b JOIN submissions s
          ON s.run_id=b.run_id AND s.submission_id=b.submission_id
          WHERE b.run_id=NEW.run_id AND b.submission_id=NEW.submission_id
            AND b.attempt_id=NEW.attempt_id AND b.observation_id=NEW.observation_id
            AND b.observation_key=NEW.observation_key AND s.certainty='accepted'
            AND json_extract(b.record_json,'$.kind')=NEW.kind
            AND json_extract(b.record_json,'$.retained.sha256')=NEW.raw_sha256
            AND s.state IN ('acknowledged','resolved'))
        BEGIN SELECT RAISE(ABORT,'observation requires accepted submission'); END""",
    """CREATE TRIGGER batch_operation_chain BEFORE INSERT ON batch_operations
        WHEN NEW.sequence != 1+(SELECT count(*) FROM batch_operations
          WHERE run_id=NEW.run_id AND shard_id=NEW.shard_id AND kind=NEW.kind)
          OR json_extract(NEW.record_json,'$.instance_id') IS NOT NEW.instance_id
          OR json_extract(NEW.record_json,'$.logical_id') IS NOT NEW.logical_id
          OR json_extract(NEW.record_json,'$.sequence') IS NOT NEW.sequence
          OR json_extract(NEW.record_json,'$.owner_token') IS NOT
            (SELECT owner_token FROM runs WHERE run_id=NEW.run_id)
          OR (NEW.sequence>1 AND NOT EXISTS(SELECT 1 FROM batch_operations p JOIN batch_facts f
            ON f.run_id=p.run_id AND f.entity_id=p.instance_id AND f.kind='operation'
            WHERE p.run_id=NEW.run_id AND p.logical_id=NEW.logical_id AND p.sequence=NEW.sequence-1
              AND json_extract(f.record_json,'$.outcome')='not_accepted'
              AND json_extract(f.record_json,'$.fence.instance_id')=p.instance_id
              AND json_extract(f.record_json,'$.fence.intent_sha256')=p.intent_sha256
              AND json_extract(f.record_json,'$.fence.sender_token')=json_extract(p.record_json,'$.owner_token')
              AND json_extract(NEW.record_json,'$.predecessor_sha256')=f.receipt_sha256
              AND json_extract(NEW.record_json,'$.payload_sha256')=json_extract(p.record_json,'$.payload_sha256')))
          OR (NEW.kind IN ('upload','create') AND EXISTS(SELECT 1 FROM batch_facts
            WHERE run_id=NEW.run_id AND kind='stop'))
          OR (NEW.kind='cancel' AND (NOT EXISTS(SELECT 1 FROM batch_facts
            WHERE run_id=NEW.run_id AND kind='cancel_all')
            OR NOT EXISTS(SELECT 1 FROM submissions s WHERE s.run_id=NEW.run_id
              AND s.batch_uid=NEW.shard_id AND s.certainty='accepted'
              AND s.remote_id=json_extract(NEW.record_json,'$.remote_id'))))
        BEGIN SELECT RAISE(ABORT,'batch mutation is stopped or exceeds its chain'); END""",
    """CREATE TRIGGER batch_submission_prepared BEFORE INSERT ON submissions
        WHEN NEW.batch_uid IS NOT NULL AND NOT EXISTS(SELECT 1 FROM batch_preparations p JOIN runs r USING(run_id)
          WHERE p.run_id=NEW.run_id AND p.shard_id=NEW.batch_uid AND r.manifest_sha256 IS NOT NULL
            AND json_extract(p.record_json,'$.member_count')=(SELECT count(*) FROM batch_members m
              WHERE m.run_id=NEW.run_id AND m.batch_uid=NEW.batch_uid))
        BEGIN SELECT RAISE(ABORT,'batch submission requires sealed membership'); END""",
)
SCHEMA_CHECKSUM = hashlib.sha256("\n".join(_STATEMENTS).encode("utf-8")).hexdigest()
_CHECKSUMS = {
    1: LEGACY_SCHEMA_CHECKSUM,
    2: SCHEMA_2_CHECKSUM,
    3: SCHEMA_3_CHECKSUM,
    4: SCHEMA_CHECKSUM,
}

# The historical registry checksums and DDL remain byte-for-byte identical.
# The activation row is installed by ManagedCatalog after namespace barriers.
_AUTHORITY_EXTENSIONS = (
    """CREATE TABLE authority_executor_locks (
        run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
        device TEXT NOT NULL,
        inode TEXT NOT NULL
    ) STRICT, WITHOUT ROWID""",
    """CREATE TABLE authority_content_stages (
        stage_id TEXT PRIMARY KEY,
        sealed_sha256 TEXT CHECK(sealed_sha256 IS NULL OR length(sealed_sha256)=64)
    ) STRICT""",
    """CREATE TABLE authority_content_chunks (
        stage_id TEXT NOT NULL REFERENCES authority_content_stages(stage_id),
        ordinal INTEGER NOT NULL CHECK(ordinal>=0),
        body BLOB NOT NULL CHECK(length(body) BETWEEN 1 AND 262144),
        PRIMARY KEY(stage_id, ordinal)
    ) STRICT, WITHOUT ROWID""",
    """CREATE TABLE authority_objects (
        sha256 TEXT PRIMARY KEY CHECK(length(sha256)=64),
        byte_length INTEGER NOT NULL CHECK(byte_length>=0),
        stage_id TEXT NOT NULL UNIQUE REFERENCES authority_content_stages(stage_id)
    ) STRICT""",
    """CREATE TABLE authority_references (
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        relative_name TEXT NOT NULL,
        sha256 TEXT NOT NULL REFERENCES authority_objects(sha256),
        PRIMARY KEY(run_id, relative_name)
    ) STRICT, WITHOUT ROWID""",
    """CREATE TABLE authority_reservations (
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        operation_id TEXT NOT NULL,
        remaining INTEGER NOT NULL CHECK(remaining>=0),
        byte_limit INTEGER NOT NULL CHECK(byte_limit>0 AND remaining<=byte_limit),
        PRIMARY KEY(run_id, operation_id)
    ) STRICT, WITHOUT ROWID""",
    """CREATE TABLE authority_reservation_charges (
        run_id TEXT NOT NULL,
        operation_id TEXT NOT NULL,
        fact_sha256 TEXT NOT NULL CHECK(length(fact_sha256)=64),
        charge INTEGER NOT NULL CHECK(charge>0),
        PRIMARY KEY(run_id, operation_id, fact_sha256),
        FOREIGN KEY(run_id, operation_id) REFERENCES authority_reservations(run_id, operation_id)
    ) STRICT, WITHOUT ROWID""",
    """CREATE TABLE authority_cuts (
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        cut_id TEXT NOT NULL CHECK(length(cut_id)=64),
        cut_json TEXT NOT NULL CHECK(json_valid(cut_json)),
        PRIMARY KEY(run_id, cut_id)
    ) STRICT, WITHOUT ROWID""",
    """CREATE TRIGGER authority_chunks_sealed_insert BEFORE INSERT ON authority_content_chunks
        WHEN EXISTS(SELECT 1 FROM authority_content_stages WHERE stage_id=NEW.stage_id AND sealed_sha256 IS NOT NULL)
          OR EXISTS(SELECT 1 FROM authority_objects WHERE stage_id=NEW.stage_id)
        BEGIN SELECT RAISE(ABORT,'authority content is sealed'); END""",
    """CREATE TRIGGER authority_sealed_stage_no_rewrite BEFORE UPDATE ON authority_content_stages
        WHEN OLD.sealed_sha256 IS NOT NULL AND OLD.sealed_sha256 IS NOT NEW.sealed_sha256
        BEGIN SELECT RAISE(ABORT,'authority stage is sealed'); END""",
    """CREATE TRIGGER authority_chunks_no_update BEFORE UPDATE ON authority_content_chunks
        BEGIN SELECT RAISE(ABORT,'authority content is immutable'); END""",
    """CREATE TRIGGER authority_chunks_sealed_delete BEFORE DELETE ON authority_content_chunks
        WHEN EXISTS(SELECT 1 FROM authority_objects WHERE stage_id=OLD.stage_id)
        BEGIN SELECT RAISE(ABORT,'authority content is sealed'); END""",
    *(
        f"""CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table}
            BEGIN SELECT RAISE(ABORT,'authority record is immutable'); END"""
        for table in (
            "authority_executor_locks",
            "authority_objects",
            "authority_references",
            "authority_cuts",
            "authority_reservation_charges",
        )
        for action in ("UPDATE", "DELETE")
    ),
)
_AUTHORITY_V5_STATEMENTS = _STATEMENTS + _AUTHORITY_EXTENSIONS
_AUTHORITY_STATEMENTS = _AUTHORITY_V5_STATEMENTS + (
    "CREATE INDEX authority_open_reservations ON authority_reservations(remaining) "
    "WHERE remaining>0",
)
_AUTHORITY_CHECKSUM = hashlib.sha256(
    "\n".join(_AUTHORITY_STATEMENTS).encode("utf-8")
).hexdigest()
_AUTHORITY_CHECKSUMS = {
    5: hashlib.sha256("\n".join(_AUTHORITY_V5_STATEMENTS).encode("utf-8")).hexdigest(),
    AUTHORITY_SCHEMA_VERSION: _AUTHORITY_CHECKSUM,
}


def verify_authority_schema(connection: sqlite3.Connection) -> None:
    """Verify the managed schema only through a checked authority connection."""
    _verify(connection, _AUTHORITY_CHECKSUMS)


def initialize_authority_schema(connection: sqlite3.Connection) -> None:
    """Called only by managed bootstrap. Never upgrades a historical database."""
    _initialize(connection, authority=True)


def _schema_digest(connection: sqlite3.Connection) -> str:
    objects = connection.execute(
        "SELECT type,name,sql FROM sqlite_master "
        "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name"
    ).fetchall()
    payload = json.dumps([list(row) for row in objects], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify(connection: sqlite3.Connection) -> None:
    """Verify an existing schema without initializing, migrating or writing.

    The caller supplies its read transaction, so version, migration evidence and
    actual structure are checked against the same committed database snapshot.
    """
    _verify(connection, _CHECKSUMS)


def _verify(connection: sqlite3.Connection, checksums: dict[int, str]) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version not in checksums:
        raise SchemaVersionError("unsupported database schema version")
    migrations = connection.execute(
        "SELECT version,checksum,schema_sha256 FROM schema_migrations ORDER BY version"
    ).fetchall()
    if len(migrations) != 1 or tuple(migrations[0][:2]) != (
        version,
        checksums[version],
    ):
        raise SchemaVersionError("database migration checksum is inconsistent")
    if migrations[0][2] != _schema_digest(connection):
        raise SchemaVersionError("database schema integrity check failed")


def initialize(connection: sqlite3.Connection) -> None:
    """Create or verify schema in one transaction; never silently migrate.

    Call with autocommit enabled and no open transaction. The repository owns
    connection WAL/synchronous/busy-timeout configuration. Foreign keys are
    enabled here as well so direct schema users cannot omit them accidentally.
    """
    _initialize(connection, authority=False)


def _initialize(connection: sqlite3.Connection, *, authority: bool) -> None:
    if connection.in_transaction:
        raise SchemaVersionError("schema initialization needs an idle connection")
    target = AUTHORITY_SCHEMA_VERSION if authority else SCHEMA_VERSION
    checksums = _AUTHORITY_CHECKSUMS if authority else _CHECKSUMS
    statements = _AUTHORITY_STATEMENTS if authority else _STATEMENTS
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        initial_version = connection.execute("PRAGMA user_version").fetchone()[0]
        connection.execute("BEGIN IMMEDIATE" if initial_version == 0 else "BEGIN")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != 0 and version not in checksums:
            raise SchemaVersionError("unsupported database schema version")
        if version == 0:
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' AND name != ?",
                ("_authority_activation" if authority else "",),
            ).fetchone():
                raise SchemaVersionError(
                    "unversioned database already contains a schema"
                )
            for statement in statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations(version,name,checksum,schema_sha256,applied_at) VALUES (?,?,?,?,?)",
                (
                    target,
                    "managed_authority" if authority else "durable_foundation",
                    checksums[target],
                    _schema_digest(connection),
                    utc_now(),
                ),
            )
            connection.execute(f"PRAGMA user_version={target}")
        else:
            _verify(connection, checksums)
        connection.commit()
    except sqlite3.DatabaseError as exc:
        connection.rollback()
        raise SchemaVersionError("database schema initialization failed") from exc
    except BaseException:
        connection.rollback()
        raise
