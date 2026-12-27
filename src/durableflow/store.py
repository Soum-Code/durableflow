"""Append-only persistence on SQLite (default) or PostgreSQL.

A store wraps one connection. Use one store per thread.
"""

from __future__ import annotations

import json
import sqlite3
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from durableflow.errors import ConcurrentWriteError, RunNotFoundError, StoreError
from durableflow.events import Event, RunRecord, canonical_json

_TABLES = """
CREATE TABLE IF NOT EXISTS durableflow_runs (
    run_id        TEXT PRIMARY KEY,
    agent         TEXT NOT NULL,
    parent_run_id TEXT REFERENCES durableflow_runs (run_id),
    fork_step     INTEGER CHECK (fork_step >= 0),
    created_at    TEXT NOT NULL,
    CHECK ((parent_run_id IS NULL) = (fork_step IS NULL))
);
CREATE TABLE IF NOT EXISTS durableflow_events (
    run_id     TEXT NOT NULL REFERENCES durableflow_runs (run_id),
    seq        INTEGER NOT NULL,
    step       INTEGER,
    type       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prev_hash  TEXT NOT NULL,
    hash       TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""

# The insert triggers also stop INSERT OR REPLACE, which skips delete triggers.
_SQLITE_TRIGGERS = """
CREATE TRIGGER IF NOT EXISTS durableflow_events_no_update BEFORE UPDATE ON durableflow_events
BEGIN SELECT RAISE(ABORT, 'durableflow_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS durableflow_events_no_delete BEFORE DELETE ON durableflow_events
BEGIN SELECT RAISE(ABORT, 'durableflow_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS durableflow_events_contiguous BEFORE INSERT ON durableflow_events
WHEN NEW.seq <> (SELECT COALESCE(MAX(seq) + 1, 0) FROM durableflow_events WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'events.seq must be the next sequence number'); END;
CREATE TRIGGER IF NOT EXISTS durableflow_runs_no_update BEFORE UPDATE ON durableflow_runs
BEGIN SELECT RAISE(ABORT, 'durableflow_runs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS durableflow_runs_no_delete BEFORE DELETE ON durableflow_runs
BEGIN SELECT RAISE(ABORT, 'durableflow_runs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS durableflow_runs_no_replace BEFORE INSERT ON durableflow_runs
WHEN EXISTS (SELECT 1 FROM durableflow_runs WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'run_id already exists'); END;
"""

_POSTGRES_TRIGGERS = """
CREATE FUNCTION durableflow_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only', TG_TABLE_NAME
        USING ERRCODE = 'integrity_constraint_violation';
END $$;
CREATE FUNCTION durableflow_contiguous() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.seq <> (SELECT COALESCE(MAX(seq) + 1, 0) FROM durableflow_events WHERE run_id = NEW.run_id) THEN
        RAISE EXCEPTION 'events.seq must be the next sequence number'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER durableflow_events_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON durableflow_events
    FOR EACH STATEMENT EXECUTE FUNCTION durableflow_append_only();
CREATE TRIGGER durableflow_events_contiguous BEFORE INSERT ON durableflow_events
    FOR EACH ROW EXECUTE FUNCTION durableflow_contiguous();
CREATE TRIGGER durableflow_runs_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON durableflow_runs
    FOR EACH STATEMENT EXECUTE FUNCTION durableflow_append_only();
"""

_INSERT_RUN = (
    "INSERT INTO durableflow_runs (run_id, agent, parent_run_id, fork_step, created_at) VALUES (?, ?, ?, ?, ?)"
)
_INSERT_EVENT = (
    "INSERT INTO durableflow_events (run_id, seq, step, type, payload, created_at, prev_hash, hash) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)
_SELECT_RUNS = "SELECT run_id, agent, parent_run_id, fork_step, created_at FROM durableflow_runs"
_SELECT_EVENTS = (
    "SELECT seq, step, type, payload, created_at, prev_hash, hash "
    "FROM durableflow_events WHERE run_id = ? ORDER BY seq"
)


def _event_row(run_id: str, event: Event) -> tuple[object, ...]:
    return (
        run_id,
        event.seq,
        event.step,
        event.type.value,
        canonical_json(event.payload),
        event.created_at,
        event.prev_hash,
        event.hash,
    )


def _run_from_row(row: Sequence[Any]) -> RunRecord:
    return RunRecord(
        run_id=row[0], agent=row[1], parent_run_id=row[2], fork_step=row[3], created_at=row[4]
    )


class SqlStore(ABC):
    """Shared implementation; subclasses supply the connection and dialect."""

    _connection: Any
    _errors: tuple[type[Exception], type[Exception]]
    """The driver's (IntegrityError, base Error) classes."""

    @abstractmethod
    def _transaction(self) -> AbstractContextManager[object]:
        """Commit on success, roll back on any exception."""

    def _sql(self, statement: str) -> str:
        return statement

    @contextmanager
    def _translate_errors(self) -> Iterator[None]:
        integrity_error, base_error = self._errors
        try:
            yield
        except integrity_error as exc:
            raise ConcurrentWriteError(f"write rejected: {exc}") from exc
        except base_error as exc:
            raise StoreError(f"{type(exc).__name__}: {exc}") from exc

    def create_run(self, run: RunRecord, events: Sequence[Event]) -> None:
        """Atomically insert a run together with its opening events."""
        row = (run.run_id, run.agent, run.parent_run_id, run.fork_step, run.created_at)
        with self._translate_errors(), self._transaction():
            self._connection.execute(self._sql(_INSERT_RUN), row)
            self._connection.cursor().executemany(
                self._sql(_INSERT_EVENT), [_event_row(run.run_id, event) for event in events]
            )

    def append(self, run_id: str, event: Event) -> None:
        """Durably append one event; it is committed when this returns."""
        with self._translate_errors():
            self._connection.execute(self._sql(_INSERT_EVENT), _event_row(run_id, event))

    def get_run(self, run_id: str) -> RunRecord:
        with self._translate_errors():
            row = self._connection.execute(
                self._sql(f"{_SELECT_RUNS} WHERE run_id = ?"), (run_id,)
            ).fetchone()
        if row is None:
            raise RunNotFoundError(f"no run with id {run_id!r}")
        return _run_from_row(row)

    def list_runs(self) -> list[RunRecord]:
        with self._translate_errors():
            rows = self._connection.execute(f"{_SELECT_RUNS} ORDER BY created_at, run_id").fetchall()
        return [_run_from_row(row) for row in rows]

    def read_events(self, run_id: str) -> list[Event]:
        with self._translate_errors():
            rows = self._connection.execute(self._sql(_SELECT_EVENTS), (run_id,)).fetchall()
        return [
            Event(
                seq=row[0],
                step=row[1],
                type=row[2],
                payload=json.loads(row[3]),
                created_at=row[4],
                prev_hash=row[5],
                hash=row[6],
            )
            for row in rows
        ]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> SqlStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SqliteStore(SqlStore):
    _errors = (sqlite3.IntegrityError, sqlite3.Error)

    def __init__(self, path: str = "durableflow.db") -> None:
        with self._translate_errors():
            self._connection = sqlite3.connect(path, isolation_level=None, timeout=30)
            try:
                self._enable_wal()
                # FULL fsyncs every commit. NORMAL is faster but can lose the
                # latest commits on power loss, which would break write-ahead.
                self._connection.execute("PRAGMA synchronous = FULL")
                self._connection.execute("PRAGMA foreign_keys = ON")
                self._connection.executescript(_TABLES + _SQLITE_TRIGGERS)
            except sqlite3.Error:
                self._connection.close()
                raise

    def _enable_wal(self) -> None:
        # SQLite's own timeout does not cover several connections converting a
        # new database at once.
        deadline = time.monotonic() + 30
        while True:
            try:
                self._connection.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() > deadline:
                    raise
                time.sleep(0.01)

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._connection.execute("COMMIT")
        except BaseException:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise


class PostgresStore(SqlStore):
    def __init__(self, url: str) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise StoreError(
                'PostgreSQL support is not installed; run: pip install "durableflow[postgres]"'
            ) from exc
        self._errors = (psycopg.IntegrityError, psycopg.Error)
        with self._translate_errors():
            self._connection = psycopg.connect(url, autocommit=True)
            try:
                with self._connection.transaction():
                    # Serialise concurrent first-time schema creation.
                    self._connection.execute(
                        "SELECT pg_advisory_xact_lock(hashtext('durableflow.schema'))"
                    )
                    # Only when missing: creating triggers locks the tables.
                    found = self._connection.execute(
                        "SELECT to_regclass('durableflow_events')"
                    ).fetchone()
                    if found[0] is None:
                        self._connection.execute(_TABLES + _POSTGRES_TRIGGERS)
            except psycopg.Error:
                self._connection.close()
                raise

    def _transaction(self) -> AbstractContextManager[object]:
        transaction: AbstractContextManager[object] = self._connection.transaction()
        return transaction

    def _sql(self, statement: str) -> str:
        return statement.replace("?", "%s")


def open_store(target: str) -> SqlStore:
    """Open a ``postgresql://`` URL, or treat ``target`` as a SQLite path."""
    if target.startswith(("postgresql://", "postgres://")):
        return PostgresStore(target)
    return SqliteStore(target)
