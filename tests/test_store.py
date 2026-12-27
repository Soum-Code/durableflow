from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from durableflow import SqliteStore, SqlStore, load_events, open_store
from durableflow.errors import (
    ConcurrentWriteError,
    JournalCorruptError,
    RunNotFoundError,
    StoreError,
)
from durableflow.events import Event, EventType, RunRecord, next_event, utc_now


def seed(store: SqlStore, run_id: str = "r1") -> Event:
    first = next_event(None, EventType.RUN_STARTED, {"input": {"b": 1.0, "a": "\u0000é"}})
    store.create_run(RunRecord(run_id=run_id, agent="a", created_at=utc_now()), [first])
    return first


def test_events_round_trip_byte_exactly(store: SqlStore) -> None:
    first = seed(store)
    second = next_event(first, EventType.STATE_CHANGED, {"key": "k", "value": 1e300}, step=0)
    store.append("r1", second)
    assert load_events(store, "r1") == [first, second]


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE durableflow_events SET payload = '{}'",
        "DELETE FROM durableflow_events",
        "UPDATE durableflow_runs SET agent = 'x'",
        "DELETE FROM durableflow_runs",
    ],
)
def test_database_rejects_mutation(store: SqlStore, statement: str) -> None:
    first = seed(store)
    with pytest.raises(store._errors[0], match="append-only"):
        store._connection.execute(statement)
    assert load_events(store, "r1") == [first]


def test_sqlite_rejects_insert_or_replace(tmp_path: Path) -> None:
    with SqliteStore(str(tmp_path / "j.db")) as store:
        first = seed(store)
        with pytest.raises(store._errors[0], match="next sequence number"):
            store._connection.execute(
                "INSERT OR REPLACE INTO durableflow_events VALUES ('r1', 0, NULL, 'x', '{}', '', '', '')"
            )
        with pytest.raises(store._errors[0], match="already exists"):
            store._connection.execute("INSERT OR REPLACE INTO durableflow_runs VALUES ('r1','x',NULL,NULL,'')")
        assert load_events(store, "r1") == [first]


def test_second_writer_loses(store: SqlStore, store_url: str) -> None:
    first = seed(store)
    with open_store(store_url) as rival:
        store.append("r1", next_event(first, EventType.RUN_COMPLETED, {"output": 1}))
        with pytest.raises(ConcurrentWriteError):
            rival.append("r1", next_event(first, EventType.RUN_COMPLETED, {"output": 2}))
    assert load_events(store, "r1")[-1].payload == {"output": 1}


def test_failed_create_leaves_nothing_behind(store: SqlStore) -> None:
    first = seed(store)
    run = RunRecord(run_id="r2", agent="a", created_at=utc_now())
    with pytest.raises(ConcurrentWriteError):
        store.create_run(run, [first, first])
    with pytest.raises(RunNotFoundError):
        store.get_run("r2")


def test_corruption_is_detected(tmp_path: Path) -> None:
    with SqliteStore(str(tmp_path / "j.db")) as store:
        seed(store)
        store._connection.execute("DROP TRIGGER durableflow_events_no_update")
        store._connection.execute("UPDATE durableflow_events SET payload = '{\"input\":2}'")
        with pytest.raises(JournalCorruptError, match="hash chain broken at seq 0"):
            load_events(store, "r1")


def test_new_database_can_be_opened_by_several_workers_at_once(tmp_path: Path) -> None:
    with ThreadPoolExecutor(6) as pool:
        for attempt in range(10):
            path = str(tmp_path / f"{attempt}.db")
            list(pool.map(lambda _, path=path: open_store(path).close(), range(6)))


def test_unopenable_database_is_a_store_error(tmp_path: Path) -> None:
    with pytest.raises(StoreError):
        open_store(str(tmp_path / "missing" / "j.db"))
