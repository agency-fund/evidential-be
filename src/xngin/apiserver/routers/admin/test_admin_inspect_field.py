"""Tests of the field inspection endpoint, which summarizes a field's values for the filter builder."""

import math
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy
from sqlalchemy import Column, Double, Engine, MetaData, Table, event, insert, select, text, update
from sqlalchemy.orm import Session

from xngin.apiserver import database
from xngin.apiserver.dwh import queries
from xngin.apiserver.routers.admin.admin_api_types import (
    CreateDatasourceRequest,
    CreateOrganizationRequest,
    ExemplarsSummary,
    ExtentSummary,
    FieldValueCount,
    NoSummary,
    UpdateDatasourceRequest,
)
from xngin.apiserver.routers.common_enums import DataType, NoSummaryReason
from xngin.apiserver.settings import Dsn
from xngin.apiserver.sqla import tables
from xngin.apiserver.testing.admin_api_client import AdminAPIClient
from xngin.apiserver.testing.assertions import expect_status_code
from xngin.apiserver.testing.helpers import convert_dwh_to_create_api_dsn, get_queries_test_uri

pytest_plugins = ("xngin.apiserver.dwh.dwh_test_helpers",)

TABLE = "test_field_summary"
EMPTY_TABLE = "test_field_summary_empty"


@pytest.fixture(name="datasource_id")
def fixture_datasource_id(aclient: AdminAPIClient, field_summary_tables) -> str:
    """A datasource connected to the database holding field_summary_tables."""
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="inspect field")).data.id
    dsn = Dsn.from_url(get_queries_test_uri().connect_url.render_as_string(hide_password=False))
    return aclient.create_datasource(
        body=CreateDatasourceRequest(
            organization_id=org_id, name="inspect field", dsn=convert_dwh_to_create_api_dsn(dsn)
        )
    ).data.id


@pytest.fixture(name="dwh_statements")
def fixture_dwh_statements(datasource_id):
    """Captures the SQL text of every statement executed by any engine during the test."""
    statements: list[str] = []

    def capture(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", capture)
    try:
        yield statements
    finally:
        event.remove(Engine, "before_cursor_execute", capture)


def cached_rows(xngin_session: Session, datasource_id: str) -> list[tables.DatasourceFieldsInspected]:
    xngin_session.expire_all()
    return list(
        xngin_session.scalars(
            select(tables.DatasourceFieldsInspected).where(
                tables.DatasourceFieldsInspected.datasource_id == datasource_id
            )
        )
    )


def test_inspect_string_field_returns_exemplars(aclient: AdminAPIClient, datasource_id):
    before = datetime.now(UTC)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert response.field_name == "str_col"
    assert response.data_type == DataType.CHARACTER_VARYING
    assert before <= response.computed_at <= datetime.now(UTC)
    assert response.summary == ExemplarsSummary(
        kind="exemplars",
        values=[
            FieldValueCount(value="b", count=2),
            FieldValueCount(value="a", count=1),
            FieldValueCount(value="c", count=1),
        ],
        truncated=False,
        approx_distinct=3,
    )


@pytest.mark.parametrize(
    ("field_name", "data_type", "expected_json"),
    [
        pytest.param("int_col", DataType.INTEGER, {"min": -3, "max": 10}, id="integer"),
        pytest.param("double_col", DataType.DOUBLE_PRECISION, {"min": -2.5, "max": 1.5}, id="double"),
        pytest.param("numeric_col", DataType.NUMERIC, {"min": -1.0, "max": 10.25}, id="numeric"),
        pytest.param(
            "bigint_col",
            DataType.BIGINT,
            {"min": "-9007199254740995", "max": "9007199254740993"},
            id="bigint_as_string",
        ),
        pytest.param("date_col", DataType.DATE, {"min": "2024-01-01", "max": "2024-03-01"}, id="date"),
        pytest.param(
            "ts_col",
            DataType.TIMESTAMP_WITHOUT_TIMEZONE,
            {"min": "2023-12-31T23:59:59", "max": "2024-02-01T00:00:30"},
            id="timestamp",
        ),
    ],
)
def test_inspect_extent_field(aclient: AdminAPIClient, datasource_id, field_name, data_type, expected_json):
    result = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name=field_name)
    assert result.data.data_type == data_type
    # Compare the JSON itself: a bigint must arrive as a string, and an integer as an integer.
    summary_json = result.response.json()["summary"]
    assert summary_json == {"kind": "extent", "null_count": 1, **expected_json}
    assert [type(summary_json["min"]), type(summary_json["max"])] == [
        type(expected_json["min"]),
        type(expected_json["max"]),
    ]
    assert isinstance(result.data.summary, ExtentSummary)


def test_inspect_high_cardinality_field_returns_no_values(aclient: AdminAPIClient, datasource_id, mocker):
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 2)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert response.summary == NoSummary(kind="none", reason=NoSummaryReason.HIGH_CARDINALITY)


@pytest.mark.parametrize("field_name", ["str_col", "int_col"])
def test_inspect_field_of_empty_table(aclient: AdminAPIClient, datasource_id, field_name):
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=EMPTY_TABLE, field_name=field_name
    ).data
    assert response.summary == NoSummary(kind="none", reason=NoSummaryReason.EMPTY)


@pytest.mark.parametrize(
    ("field_name", "data_type"),
    [
        ("uuid_col", DataType.UUID),
        ("bool_col", DataType.BOOLEAN),
        ("tstz_col", DataType.TIMESTAMP_WITH_TIMEZONE),
    ],
)
def test_inspect_unsupported_field_does_not_query_it(
    aclient: AdminAPIClient, datasource_id, dwh_statements, field_name, data_type
):
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name=field_name
    ).data
    assert response.data_type == data_type
    assert response.summary == NoSummary(kind="none", reason=NoSummaryReason.UNSUPPORTED_TYPE)
    # The table is reflected, which names it only in bind parameters, but no statement reads the field.
    assert dwh_statements, "expected statements to be captured"
    assert not [s for s in dwh_statements if field_name in s]


def test_inspect_field_fresh_cache_skips_dwh(aclient: AdminAPIClient, datasource_id, mocker):
    first = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    mocker.patch(
        "xngin.apiserver.routers.admin.admin_api.DwhSession.open", side_effect=AssertionError("DWH was contacted")
    )
    second = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert second.data == first.data


def test_inspect_field_stale_cache_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    stale = datetime.now(UTC) - timedelta(seconds=60)
    xngin_session.execute(
        update(tables.DatasourceFieldsInspected)
        .where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
        .values(computed_at=stale)
    )
    xngin_session.commit()
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_CACHE_TTL_SECS", 30)

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert second.computed_at > first.computed_at
    assert second.summary == first.summary
    [row] = cached_rows(xngin_session, datasource_id)
    assert row.computed_at == second.computed_at


def test_inspect_field_refresh_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col", refresh=True
    ).data
    assert second.computed_at > first.computed_at
    [row] = cached_rows(xngin_session, datasource_id)
    assert row.computed_at == second.computed_at


def test_inspect_field_timeout_returns_no_summary_and_is_reused_briefly(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    stalled = mocker.patch("xngin.apiserver.dwh.queries.summarize_field", side_effect=stall)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 2)
    try:
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
        ).data
    finally:
        release.set()
    assert response.data_type == DataType.INTEGER
    assert response.summary == NoSummary(kind="none", reason=NoSummaryReason.TIMEOUT)
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    # Within the timeout TTL, the timeout is returned without starting another warehouse query.
    again = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert again == response
    assert stalled.call_count == 1

    # Once it expires, the summary is computed again.
    mocker.stopall()
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_CACHE_TTL_SECS", 0)
    recomputed = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert isinstance(recomputed.summary, ExtentSummary)


def test_inspect_field_limits_each_query_to_the_time_left(aclient: AdminAPIClient, datasource_id, mocker):
    observed_ms = []

    def record_statement_timeout(session: Session, *_args, query_options, **_kwargs):
        for _ in range(2):
            assert query_options() == {}
            observed_ms.append(
                int(
                    session.execute(
                        text("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'")
                    ).scalar_one()
                )
            )
            time.sleep(0.05)
        return NoSummary(kind="none", reason=NoSummaryReason.EMPTY)

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", record_statement_timeout)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 7)
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    first, second = observed_ms
    assert 0 < second < first <= 7000


def test_inspect_field_postgres_statement_timeout_returns_no_summary(aclient: AdminAPIClient, datasource_id, mocker):
    """A query that Postgres cancels for exceeding statement_timeout is reported like our own deadline."""

    def sleep(session: Session, *_args, **_kwargs):
        session.execute(text("SET LOCAL statement_timeout = 10"))
        session.execute(text("SELECT pg_sleep(5)"))

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", sleep)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert response.summary == NoSummary(kind="none", reason=NoSummaryReason.TIMEOUT)


def test_inspect_unknown_field(aclient: AdminAPIClient, datasource_id):
    with expect_status_code(424, code_eq="dwh_column_not_found", message_contains="'nope' does not exist"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="nope")


def test_inspect_field_of_unknown_table(aclient: AdminAPIClient, datasource_id):
    with expect_status_code(424, code_eq="dwh_table_not_found"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name="nope", field_name="int_col")


def test_inspect_field_outside_organization_is_not_found(aclient_unpriv: AdminAPIClient, datasource_id):
    with expect_status_code(404, text="Datasource not found."):
        aclient_unpriv.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")


def test_inspect_field_of_nodwh_datasource(aclient: AdminAPIClient):
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="nodwh inspect field")).data.id
    nodwh_ds_id = aclient.get_organization(organization_id=org_id).data.datasources[0].id
    with expect_status_code(400, text="Only remote datasources may be inspected."):
        aclient.inspect_field_in_datasource(datasource_id=nodwh_ds_id, table_name=TABLE, field_name="int_col")


def test_updating_datasource_invalidates_cached_fields(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    aclient.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(name="renamed"))
    assert cached_rows(xngin_session, datasource_id) == []


def test_deleting_datasource_deletes_cached_fields(xngin_session: Session, aclient: AdminAPIClient, datasource_id):
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    xngin_session.execute(sqlalchemy.delete(tables.Datasource).where(tables.Datasource.id == datasource_id))
    xngin_session.commit()
    assert cached_rows(xngin_session, datasource_id) == []


def test_inspect_field_with_nan_and_infinity_returns_null_bounds(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, queries_dwh_engine
):
    nan_table = Table("test_field_summary_nan", MetaData(), Column("x", Double))
    nan_table.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(insert(nan_table), [{"x": 1.0}, {"x": math.nan}, {"x": -math.inf}])
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=nan_table.name, field_name="x"
        ).data
    finally:
        nan_table.drop(queries_dwh_engine)
    # Postgres sorts NaN above every number, so the max is NaN and the min is -Infinity.
    assert response.summary == ExtentSummary(kind="extent", min=None, max=None, null_count=0)
    assert len(cached_rows(xngin_session, datasource_id)) == 1


def test_inspect_field_unreadable_cache_row_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    xngin_session.execute(
        update(tables.DatasourceFieldsInspected)
        .where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
        .values(response={"written_by": "an older release"})
    )
    xngin_session.commit()

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert second.summary == first.summary
    assert second.computed_at > first.computed_at
    [row] = cached_rows(xngin_session, datasource_id)
    assert row.response["summary"] == first.summary.model_dump(mode="json")


def test_inspect_field_cutoff_change_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker):
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 2)
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert first.summary == NoSummary(kind="none", reason=NoSummaryReason.HIGH_CARDINALITY)
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 3)
    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert isinstance(second.summary, ExemplarsSummary)


def test_inspect_string_field_values_are_not_stored(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert isinstance(first.summary, ExemplarsSummary)
    assert cached_rows(xngin_session, datasource_id) == []

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert second.computed_at > first.computed_at


def test_reinspecting_table_deletes_summaries_whose_type_changed(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id
):
    for field_name in ("int_col", "date_col"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name=field_name)
    # Simulate int_col having been a bigint when its summary was computed.
    stale = xngin_session.get(tables.DatasourceFieldsInspected, (datasource_id, TABLE, "int_col"))
    assert stale is not None
    stale.response = {**stale.response, "data_type": DataType.BIGINT}
    xngin_session.commit()

    aclient.inspect_table_in_datasource(datasource_id=datasource_id, table_name=TABLE, refresh=True)
    assert [row.field_name for row in cached_rows(xngin_session, datasource_id)] == ["date_col"]


def test_inspect_field_releases_app_database_transaction_during_warehouse_work(
    aclient: AdminAPIClient, datasource_id, mocker
):
    summarize = queries.summarize_field
    idle_in_transaction = []

    def count_idle_in_transaction(*args, **kwargs):
        with database.get_engine().connect() as conn:
            idle_in_transaction.append(
                conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                        "AND state = 'idle in transaction' AND pid <> pg_backend_pid()"
                    )
                ).scalar_one()
            )
        return summarize(*args, **kwargs)

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", count_idle_in_transaction)
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert idle_in_transaction == [0]
