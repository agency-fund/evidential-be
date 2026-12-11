"""Tests of the database commands against the local Postgres testing warehouse."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
import typer
from sqlalchemy import make_url

from xngin.apiserver import flags
from xngin.apiserver.testing import pg_helpers
from xngin.cli.commands.databases import drop_leftover_schemas


def _psycopg_dsn() -> str:
    """The testing DWH's DSN, in the form psycopg.connect accepts."""
    return make_url(flags.XNGIN_DEVDWH_DSN).set(drivername="postgresql").render_as_string(hide_password=False)


def _existing(names: list[str]) -> set[str]:
    with psycopg.connect(_psycopg_dsn()) as conn:
        rows = conn.execute(t"SELECT nspname FROM pg_namespace WHERE nspname = ANY({names})").fetchall()
    return {name for (name,) in rows}


@pytest.fixture(name="schemas")
def fixture_schemas() -> Iterator[tuple[str, str]]:
    """Creates the schemas of a run that started two days ago and of this run, each holding a table, in the testing
    DWH. They are dropped afterwards.
    """
    base = f"leftover_{uuid.uuid4().hex[:8]}"
    started = (datetime.now(UTC) - timedelta(days=2)).strftime(pg_helpers._STARTED_FORMAT)
    old = f"{base}_{started}_{uuid.uuid4().hex[:8]}_main"
    fresh = pg_helpers.with_name_suffix(base)
    with psycopg.connect(_psycopg_dsn(), autocommit=True) as conn:
        for name in (old, fresh):
            conn.execute(t"CREATE SCHEMA {name:i}")
            conn.execute(t"CREATE TABLE {name:i}.t (id INTEGER)")
    yield old, fresh
    with psycopg.connect(_psycopg_dsn(), autocommit=True) as conn:
        for name in (old, fresh):
            conn.execute(t"DROP SCHEMA IF EXISTS {name:i} CASCADE")


def test_drop_leftover_schemas_drops_only_the_schemas_of_day_old_runs(schemas: tuple[str, str]):
    old, fresh = schemas

    drop_leftover_schemas(flags.XNGIN_DEVDWH_DSN)

    assert _existing([old, fresh]) == {fresh}


def test_drop_leftover_schemas_rejects_other_databases():
    with pytest.raises(typer.Exit) as excinfo:
        drop_leftover_schemas("bigquery://project/dataset")

    assert excinfo.value.exit_code == 2
