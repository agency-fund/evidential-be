"""Tests for queries.py."""

import pytest
from sqlalchemy import Boolean, Column, MetaData, String, Table, event, insert, text
from sqlalchemy.exc import DataError
from sqlalchemy.orm import Session

from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.dwh.queries import find_field, get_raw_metric_stats, summarize_field
from xngin.apiserver.exceptions_common import DwhColumnNotFoundError, DwhConfigurationError, LateValidationError
from xngin.apiserver.routers.admin.admin_api_types import (
    BooleanSummary,
    ExemplarsSummary,
    ExtentSummary,
    FieldSummary,
    FieldValueCount,
    NoSummary,
)
from xngin.apiserver.routers.common_api_types import DesignSpecMetric, DesignSpecMetricRequest, Filter
from xngin.apiserver.routers.common_enums import DataType, MetricType, NoSummaryReason
from xngin.apiserver.routers.power_adapters import build_metric_stats
from xngin.apiserver.settings import Dsn
from xngin.apiserver.testing.helpers import DbType, get_queries_test_uri

pytest_plugins = ("xngin.apiserver.dwh.dwh_test_helpers",)


def get_stats_on_metrics(
    session: Session,
    sa_table: Table,
    metrics: list[DesignSpecMetricRequest],
    filters: list[Filter],
) -> list[DesignSpecMetric]:
    """Compose the query and the pure computation, as power_check does."""
    return build_metric_stats(get_raw_metric_stats(session, sa_table, metrics, filters), sa_table, metrics)


def test_get_stats_on_missing_metric_raises_error(queries_dwh_session, shared_sample_tables):
    with pytest.raises(LateValidationError) as exc:
        get_stats_on_metrics(
            queries_dwh_session,
            shared_sample_tables.sample_table,
            [DesignSpecMetricRequest(field_name="missing_col", metric_pct_change=0.1)],
            filters=[],
        )
    assert "Missing metrics (check your Datasource configuration): {'missing_col'}" in str(exc.value)


def test_get_stats_on_integer_metric(queries_dwh_session, shared_sample_tables):
    """Test would fail on postgres and redshift without a cast to float for different reasons."""
    rows = get_stats_on_metrics(
        queries_dwh_session,
        shared_sample_tables.sample_table,
        [DesignSpecMetricRequest(field_name="int_col", metric_pct_change=0.1)],
        filters=[],
    )

    expected = DesignSpecMetric(
        field_name="int_col",
        metric_type=MetricType.NUMERIC,
        metric_baseline=41.666666666666664,
        metric_stddev=47.76563153100307,
        available_nonnull_n=3,
        available_n=3,
    )
    assert len(rows) == 1
    actual = rows[0]
    numeric_fields = {
        "metric_baseline",
        "metric_stddev",
        "available_nonnull_n",
        "available_n",
    }
    assert actual.field_name == expected.field_name
    assert actual.metric_type == expected.metric_type
    # PG: assertion would fail due to a float vs decimal.Decimal comparison.
    # RS: assertion would fail due to avg() on int types keeps them as integers.
    assert actual.model_dump(include=numeric_fields) == pytest.approx(expected.model_dump(include=numeric_fields))


def test_get_stats_on_nullable_integer_metric(queries_dwh_session, shared_sample_tables):
    rows = get_stats_on_metrics(
        queries_dwh_session,
        shared_sample_tables.sample_nullable_table,
        [DesignSpecMetricRequest(field_name="int_col", metric_pct_change=0.1)],
        filters=[],
    )

    expected = DesignSpecMetric(
        field_name="int_col",
        metric_type=MetricType.NUMERIC,
        metric_baseline=2.0,
        metric_stddev=1.0,
        available_nonnull_n=2,
        available_n=3,
    )
    assert len(rows) == 1
    actual = rows[0]
    numeric_fields = {
        "metric_baseline",
        "metric_stddev",
        "available_nonnull_n",
        "available_n",
    }
    assert actual.field_name == expected.field_name
    assert actual.metric_type == expected.metric_type
    assert actual.model_dump(include=numeric_fields) == pytest.approx(expected.model_dump(include=numeric_fields))


def test_get_stats_on_boolean_metric(queries_dwh_session, shared_sample_tables):
    """Test would fail on postgres and redshift without casting to int to float."""
    rows = get_stats_on_metrics(
        queries_dwh_session,
        shared_sample_tables.sample_table,
        [DesignSpecMetricRequest(field_name="bool_col", metric_pct_change=0.1)],
        filters=[],
    )

    expected = DesignSpecMetric(
        field_name="bool_col",
        metric_type=MetricType.BINARY,
        metric_baseline=0.6666666666666666,
        metric_stddev=None,
        available_nonnull_n=3,
        available_n=3,
    )
    assert len(rows) == 1
    actual = rows[0]
    numeric_fields = {
        "metric_baseline",
        "metric_stddev",
        "available_nonnull_n",
        "available_n",
    }
    assert actual.field_name == expected.field_name
    assert actual.metric_type == expected.metric_type
    assert actual.model_dump(include=numeric_fields) == pytest.approx(expected.model_dump(include=numeric_fields))


def test_get_stats_on_numeric_metric(queries_dwh_session, shared_sample_tables):
    rows = get_stats_on_metrics(
        queries_dwh_session,
        shared_sample_tables.sample_table,
        [DesignSpecMetricRequest(field_name="float_col", metric_pct_change=0.1)],
        filters=[],
    )

    expected = DesignSpecMetric(
        field_name="float_col",
        metric_type=MetricType.NUMERIC,
        metric_baseline=2.492,
        metric_stddev=0.6415751449882287,
        available_nonnull_n=3,
        available_n=3,
    )
    assert len(rows) == 1
    actual = rows[0]
    numeric_fields = {
        "metric_baseline",
        "metric_stddev",
        "available_nonnull_n",
        "available_n",
    }
    assert actual.field_name == expected.field_name
    assert actual.metric_type == expected.metric_type
    # pytest.approx does a reasonable fuzzy comparison of floats for non-nested dictionaries.
    assert actual.model_dump(include=numeric_fields) == pytest.approx(expected.model_dump(include=numeric_fields))


def _pg_dsn(search_path: str) -> Dsn:
    """Builds a Dsn from the test URI with the given search_path. Skips the test if not PG.

    Connects to the 'postgres' system database rather than the test URI db so we don't interfere
    with the module-scoped queries_dwh_engine fixture.
    """
    test_db = get_queries_test_uri()
    if test_db.db_type != DbType.PG:
        pytest.skip("search_path is only supported for PostgreSQL")

    url = test_db.connect_url
    return Dsn(
        driver=url.drivername,
        host=url.host,
        port=url.port,
        user=url.username,
        password=url.password,
        dbname="postgres",
        sslmode="disable",
        search_path=search_path,
    )


@pytest.mark.parametrize(
    "search_path",
    [
        "public",
        'foo"bar',
        "public, myschema",
    ],
)
def test_search_path_is_set_on_session(search_path):
    """Verify that DwhSession sets search_path for every new PostgreSQL connection."""
    with DwhSession.open(_pg_dsn(search_path)) as dwh:
        result = dwh._on_worker(
            "search_path", lambda: dwh._session.execute(text("SELECT current_setting('search_path')")).scalar()
        )
    assert result == search_path


def test_search_path_injection_attempt_is_rejected():
    """Check that a malicious search_path string is safely passed as a value, not interpreted as SQL."""
    # Postgres rejects the value as invalid search_path list syntax, rather than interpolating. DwhSession
    # reports that as a configuration problem and keeps the driver's error as the cause.
    with (
        pytest.raises(DwhConfigurationError) as excinfo,
        DwhSession.open(_pg_dsn('public"; DROP TABLE users; --')) as dwh,
    ):
        dwh._on_worker("select 1", lambda: dwh._session.execute(text("SELECT 1")))
    assert isinstance(excinfo.value.__cause__, DataError)
    assert "invalid value for parameter" in str(excinfo.value.__cause__)


def summarize(
    session: Session, table: Table, field_name: str, *, max_exemplars: int = 100, max_distinct: int = 1000
) -> FieldSummary:
    column = find_field(table, field_name)
    return summarize_field(
        session, column, DataType.match(column.type), max_exemplars=max_exemplars, max_distinct=max_distinct
    )


def test_summarize_string_field_returns_most_frequent_values_without_null(queries_dwh_session, field_summary_tables):
    summary = summarize(queries_dwh_session, field_summary_tables.table, "str_col")
    assert summary == ExemplarsSummary(
        values=[
            FieldValueCount(value="b", count=2),
            FieldValueCount(value="a", count=1),
            FieldValueCount(value="c", count=1),
        ],
        truncated=False,
        approx_distinct=3,
    )


def test_summarize_string_field_truncates_to_max_exemplars(queries_dwh_session, field_summary_tables):
    summary = summarize(queries_dwh_session, field_summary_tables.table, "str_col", max_exemplars=2)
    assert summary == ExemplarsSummary(
        values=[FieldValueCount(value="b", count=2), FieldValueCount(value="a", count=1)],
        truncated=True,
        approx_distinct=3,
    )


def test_summarize_string_field_at_max_distinct_returns_values(queries_dwh_session, field_summary_tables):
    summary = summarize(queries_dwh_session, field_summary_tables.table, "str_col", max_distinct=3)
    assert isinstance(summary, ExemplarsSummary)
    assert summary.approx_distinct == 3


def test_summarize_string_field_above_max_distinct_is_high_cardinality(queries_dwh_session, field_summary_tables):
    summary = summarize(queries_dwh_session, field_summary_tables.table, "str_col", max_distinct=2)
    assert summary == NoSummary(reason=NoSummaryReason.HIGH_CARDINALITY)


def test_summarize_string_field_named_like_the_count(queries_dwh_engine, queries_dwh_session):
    table = Table("test_field_summary_value_count", MetaData(), Column("value_count", String), Column("count", String))
    table.drop(queries_dwh_engine, checkfirst=True)
    table.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(insert(table), [{"value_count": v, "count": v} for v in ("a", "b", "b")])
        summaries = [summarize(queries_dwh_session, table, name) for name in ("value_count", "count")]
        queries_dwh_session.rollback()  # Releases the lock that would block dropping the table.
    finally:
        table.drop(queries_dwh_engine)
    expected = ExemplarsSummary(
        values=[FieldValueCount(value="b", count=2), FieldValueCount(value="a", count=1)],
        truncated=False,
        approx_distinct=2,
    )
    assert summaries == [expected, expected]


def test_summarize_all_null_string_field_returns_no_values(queries_dwh_session, field_summary_tables):
    summary = summarize(queries_dwh_session, field_summary_tables.table, "all_null_str_col")
    assert summary == ExemplarsSummary(values=[], truncated=False, approx_distinct=0)


@pytest.mark.parametrize(
    ("field_name", "expected"),
    [
        pytest.param("int_col", ExtentSummary(min=-3, max=10, null_count=1), id="integer"),
        pytest.param("double_col", ExtentSummary(min=-2.5, max=1.5, null_count=1), id="double"),
        pytest.param("numeric_col", ExtentSummary(min=-1.0, max=10.25, null_count=1), id="numeric"),
        pytest.param(
            "bigint_col",
            ExtentSummary(min="-9007199254740995", max="9007199254740993", null_count=1),
            id="bigint_as_string",
        ),
        pytest.param("date_col", ExtentSummary(min="2024-01-01", max="2024-03-01", null_count=1), id="date"),
        pytest.param(
            "ts_col",
            ExtentSummary(min="2023-12-31T23:59:59", max="2024-02-01T00:00:30", null_count=1),
            id="timestamp",
        ),
        pytest.param("all_null_int_col", ExtentSummary(min=None, max=None, null_count=5), id="all_null"),
    ],
)
def test_summarize_extent_field(queries_dwh_session, field_summary_tables, field_name, expected):
    summary = summarize(queries_dwh_session, field_summary_tables.table, field_name)
    assert summary == expected
    # Equality alone would accept 10.0 for 10.
    assert isinstance(summary, ExtentSummary)
    assert (type(summary.min), type(summary.max)) == (type(expected.min), type(expected.max))


def test_summarize_boolean_field_counts_values_in_one_query(
    queries_dwh_engine, queries_dwh_session, field_summary_tables
):
    statements = []

    def capture(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    event.listen(queries_dwh_engine, "before_cursor_execute", capture)
    try:
        summary = summarize(queries_dwh_session, field_summary_tables.table, "bool_col")
    finally:
        event.remove(queries_dwh_engine, "before_cursor_execute", capture)
    assert summary == BooleanSummary(true_count=1, false_count=1, null_count=3)
    assert len(statements) == 1


def test_summarize_boolean_field_counts_missing_values_as_zero(queries_dwh_engine, queries_dwh_session):
    all_null = Table("test_field_summary_all_null_bool", MetaData(), Column("x", Boolean))
    all_null.drop(queries_dwh_engine, checkfirst=True)
    all_null.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(insert(all_null), [{"x": None}, {"x": None}])
        summary = summarize(queries_dwh_session, all_null, "x")
        queries_dwh_session.rollback()  # Releases the lock that would block dropping the table.
    finally:
        all_null.drop(queries_dwh_engine)
    assert summary == BooleanSummary(true_count=0, false_count=0, null_count=2)


@pytest.mark.parametrize("field_name", ["str_col", "int_col", "bigint_col", "date_col", "ts_col", "bool_col"])
def test_summarize_field_of_empty_table_is_empty(queries_dwh_session, field_summary_tables, field_name):
    summary = summarize(queries_dwh_session, field_summary_tables.empty_table, field_name)
    assert summary == NoSummary(reason=NoSummaryReason.EMPTY)


@pytest.mark.parametrize("field_name", ["uuid_col", "tstz_col"])
def test_summarize_field_of_unsupported_type(queries_dwh_session, field_summary_tables, field_name):
    if field_name not in field_summary_tables.table.columns:
        pytest.skip(f"{field_name} exists only on Postgres.")
    summary = summarize(queries_dwh_session, field_summary_tables.table, field_name)
    assert summary == NoSummary(reason=NoSummaryReason.UNSUPPORTED_TYPE)


def test_find_field_rejects_missing_field(field_summary_tables):
    with pytest.raises(
        DwhColumnNotFoundError, match="The field 'nope' does not exist in the table 'test_field_summary'"
    ):
        find_field(field_summary_tables.table, "nope")


def test_summarize_field_applies_query_options_to_each_query(
    queries_dwh_engine, queries_dwh_session, field_summary_tables
):
    observed = []

    def capture(_conn, _cursor, _statement, _parameters, context, _executemany):
        observed.append(context.execution_options.get("marker"))

    calls = iter(range(100))
    event.listen(queries_dwh_engine, "before_cursor_execute", capture)
    try:
        column = find_field(field_summary_tables.table, "str_col")
        summarize_field(
            queries_dwh_session,
            column,
            DataType.CHARACTER_VARYING,
            max_exemplars=100,
            max_distinct=1000,
            query_options=lambda: {"marker": next(calls)},
        )
    finally:
        event.remove(queries_dwh_engine, "before_cursor_execute", capture)
    # The distinct count and the top values each get fresh options.
    assert observed == [0, 1]
