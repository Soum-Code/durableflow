from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from durableflow import SqlStore, open_store
from durableflow.guard import block_network

POSTGRES_URL = os.environ.get("DURABLEFLOW_TEST_POSTGRES")


@pytest.fixture(autouse=True)
def no_external_network() -> Iterator[None]:
    """No test may reach beyond this machine, whatever it exercises."""
    with block_network():
        yield


@pytest.fixture(params=["sqlite", "postgres"])
def store_url(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    if request.param == "sqlite":
        yield str(tmp_path / "journal.db")
        return
    if POSTGRES_URL is None:
        pytest.skip("DURABLEFLOW_TEST_POSTGRES is not set")
    import psycopg

    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
        yield f"{POSTGRES_URL}?options=-csearch_path%3D{schema}"
        admin.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def store(store_url: str) -> Iterator[SqlStore]:
    with open_store(store_url) as opened:
        yield opened
