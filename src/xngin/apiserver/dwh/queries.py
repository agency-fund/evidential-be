"""Aggregate queries behind DwhSession.get_raw_metric_stats, DwhSession.get_cluster_sufficient_stats, and
DwhSession.summarize_field.

The Session these take is DwhSession's own, handed over on its helper thread. Application code
reaches these only through the DwhSession methods; tests call them directly with a test Session.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Column,
    ColumnElement,
    Executable,
    Float,
    Integer,
    Label,
    Table,
    case,
    cast,
    func,
    literal,
    select,
)
from sqlalchemy.engine import Result
from sqlalchemy.engine.row import RowMapping
from sqlalchemy.orm import Session

from xngin.apiserver.common_field_types import has_control_characters
from xngin.apiserver.dwh.field_aliases import FieldAliases
from xngin.apiserver.dwh.query_constructors import create_query_filters
from xngin.apiserver.exceptions_common import DwhColumnNotFoundError, LateValidationError
from xngin.apiserver.routers.admin.admin_api_types import (
    BooleanSummary,
    ExemplarsSummary,
    ExtentSummary,
    FieldSummary,
    FieldValueCount,
    NoSummary,
)
from xngin.apiserver.routers.common_api_types import (
    DesignSpecMetricRequest,
    Filter,
)
from xngin.apiserver.routers.common_enums import DataType, MetricType, NoSummaryReason

EXEMPLAR_DATA_TYPES = frozenset({DataType.CHARACTER_VARYING})
EXTENT_DATA_TYPES = frozenset({
    DataType.INTEGER,
    DataType.DOUBLE_PRECISION,
    DataType.NUMERIC,
    DataType.BIGINT,
    DataType.DATE,
    DataType.TIMESTAMP_WITHOUT_TIMEZONE,
})
SUMMARIZED_DATA_TYPES = EXEMPLAR_DATA_TYPES | EXTENT_DATA_TYPES | {DataType.BOOLEAN}


def get_raw_metric_stats(
    session: Session,
    sa_table: Table,
    metrics: list[DesignSpecMetricRequest],
    filters: list[Filter],
) -> RowMapping:
    """Fetch aggregate metric statistics in a single query.

    Returns one row with ``rows__count`` (total rows matching the filters) and, per
    metric, ``{alias}__mean``, ``{alias}__stddev``, and ``{alias}__count`` over its non-null
    values, where alias is the metric's FieldAliases alias. Use build_metric_stats to turn
    the row into DesignSpecMetric objects.
    """
    missing_metrics = {m.field_name for m in metrics if m.field_name not in sa_table.c}
    if len(missing_metrics) > 0:
        raise LateValidationError(f"Missing metrics (check your Datasource configuration): {missing_metrics}")

    # Include in our list of stats a total count of rows targeted by the audience filters,
    # whereas the individual aggregate functions per metric ignore NULLs by default.
    select_columns: list[Label] = [func.count().label("rows__count")]
    aliases = FieldAliases(m.field_name for m in metrics)
    for field_name, alias in aliases.name_to_aliases():
        col = sa_table.c[field_name]
        # Coerce everything to Float to avoid Decimal/Integer/Boolean issues across backends.
        if MetricType.from_python_type(col.type.python_type) is MetricType.NUMERIC:
            cast_column = cast(col, Float)
        else:  # re: avg(boolean) doesn't work on pg-like backends
            cast_column = cast(cast(col, Integer), Float)
        select_columns.extend((
            func.avg(cast_column).label(f"{alias}__mean"),
            func.stddev_pop(cast_column).label(f"{alias}__stddev"),
            func.count(col).label(f"{alias}__count"),
        ))
    filters_expr = create_query_filters(sa_table, filters)
    query = select(*select_columns).where(*filters_expr)
    return session.execute(query).mappings().one()


def get_cluster_sufficient_stats(
    session: Session,
    sa_table: Table,
    cluster_column_name: str,
    outcome_column_names: Sequence[str],
    filters: list[Filter],
    outcome_shifts: Mapping[str, float] | None = None,
) -> Sequence[RowMapping]:
    """Fetch per-cluster sufficient statistics for cluster power calculations.

    Returns one ``RowMapping`` per cluster with ``rows__count`` (all rows, including rows
    whose outcomes are null: metrics are outcomes that may be filled in as the experiment
    runs, so cluster-size statistics must count the full population) and, per outcome,
    ``{alias}__count``, ``{alias}__sum``, and ``{alias}__sumsq`` over that outcome's non-null
    values, where alias is the outcome's FieldAliases alias. ICC and cluster-size
    statistics can be computed exactly from these without fetching individual rows.
    Outcomes are SQL-cast to Float.

    ``outcome_shifts`` optionally maps outcome names to a constant subtracted from each
    value before summing (e.g. the metric's approximate mean). ICC is shift-invariant, and
    centered sums avoid the precision loss of summing squares of large raw values.
    """
    if cluster_column_name not in sa_table.c:
        raise LateValidationError(f"Cluster column '{cluster_column_name}' not found in table")
    for outcome_column_name in outcome_column_names:
        if outcome_column_name not in sa_table.c:
            raise LateValidationError(f"Outcome column '{outcome_column_name}' not found in table")

    cluster_col = sa_table.c[cluster_column_name]
    filters_expr = create_query_filters(sa_table, filters)

    select_columns: list[Label] = [func.count().label("rows__count")]
    aliases = FieldAliases(outcome_column_names)
    for outcome_column_name, alias in aliases.name_to_aliases():
        outcome_col = sa_table.c[outcome_column_name]
        # PostgreSQL cannot cast BOOLEAN directly to FLOAT; go through INTEGER first.
        if outcome_col.type.python_type is bool:
            cast_outcome = cast(cast(outcome_col, Integer), Float)
        else:
            cast_outcome = cast(outcome_col, Float)
        shift = (outcome_shifts or {}).get(outcome_column_name, 0.0)
        shifted = cast_outcome - shift
        select_columns.extend((
            func.count(outcome_col).label(f"{alias}__count"),
            func.sum(shifted).label(f"{alias}__sum"),
            func.sum(shifted * shifted).label(f"{alias}__sumsq"),
        ))

    query = select(*select_columns).where(cluster_col.is_not(None), *filters_expr).group_by(cluster_col)

    results = session.execute(query).mappings().fetchall()

    if not results:
        raise LateValidationError(f"No clusters found in column '{cluster_column_name}'")

    return results


def find_field(sa_table: Table, field_name: str) -> Column:
    """Returns the column of sa_table named field_name.

    Raises:
        DwhColumnNotFoundError: If the table has no such column, or the name has control characters.
    """
    column = sa_table.columns.get(field_name)
    if column is None or has_control_characters(field_name):
        raise DwhColumnNotFoundError(
            f"The field '{field_name}' does not exist in the table '{sa_table.name}'.", table_name=sa_table.name
        )
    return column


def summarize_field(
    session: Session,
    column: Column,
    data_type: DataType,
    *,
    max_exemplars: int,
    max_distinct: int,
    query_options: Callable[[], Mapping[str, Any]] = dict,
) -> FieldSummary:
    """Summarizes the values of column as hints for building filters.

    - String fields: up to max_exemplars most frequent non-null values, or high_cardinality above max_distinct.
    - Numeric, date, and timestamp fields: min, max, and null count.
    - Boolean fields: the number of true, false, and null values.
    - Other types: unsupported_type, without querying.

    A table with no rows returns empty. query_options is called before each query and returns its execution options.
    """

    def execute(stmt: Executable) -> Result:
        return session.execute(stmt, execution_options=query_options())

    if data_type in EXEMPLAR_DATA_TYPES:
        return _summarize_exemplars(execute, column, max_exemplars=max_exemplars, max_distinct=max_distinct)
    if data_type in EXTENT_DATA_TYPES:
        # psycopg cannot decode Postgres dates that Python cannot represent, such as infinity.
        is_postgres = session.get_bind().dialect.name == "postgresql"
        return _summarize_extent(execute, column, data_type, check_date_range=is_postgres)
    if data_type == DataType.BOOLEAN:
        return _summarize_boolean(execute, column)
    return NoSummary(reason=NoSummaryReason.UNSUPPORTED_TYPE)


def _summarize_exemplars(
    execute: Callable[[Executable], Result], column: Column, *, max_exemplars: int, max_distinct: int
) -> FieldSummary:
    # Postgres has no approximate distinct count. Counting a DISTINCT limited to max_distinct + 1 rows is portable,
    # and exact up to the cutoff.
    capped_distinct = select(column).where(column.is_not(None)).distinct().limit(max_distinct + 1).subquery()
    n_distinct = execute(select(func.count()).select_from(capped_distinct)).scalar_one()
    if n_distinct == 0:
        if execute(select(literal(1)).select_from(column.table).limit(1)).first() is None:
            return NoSummary(reason=NoSummaryReason.EMPTY)
        return ExemplarsSummary(values=[], truncated=False, approx_distinct=0)
    if n_distinct > max_distinct:
        return NoSummary(reason=NoSummaryReason.HIGH_CARDINALITY)

    # The count has no label, because ordering by one would be ambiguous for a field of the same name.
    rows = execute(
        select(column, func.count())
        .where(column.is_not(None))
        .group_by(column)
        .order_by(func.count().desc(), column)
        .limit(max_exemplars)
    ).all()
    values = [FieldValueCount(value=str(value), count=count) for value, count in rows]
    return ExemplarsSummary(values=values, truncated=n_distinct > len(values), approx_distinct=n_distinct)


def _summarize_extent(
    execute: Callable[[Executable], Result], column: Column, data_type: DataType, *, check_date_range: bool
) -> FieldSummary:
    """Summarizes the range of column. check_date_range nulls date bounds that Python cannot represent."""
    lowest: ColumnElement = func.min(column)
    highest: ColumnElement = func.max(column)
    if check_date_range and data_type in {DataType.DATE, DataType.TIMESTAMP_WITHOUT_TIMEZONE}:
        python_type = date if data_type == DataType.DATE else datetime
        lowest, highest = (
            case((bound.between(python_type.min, python_type.max), bound)) for bound in (lowest, highest)
        )
    n_rows, n_values, min_, max_ = execute(select(func.count(), func.count(column), lowest, highest)).one()
    if n_rows == 0:
        return NoSummary(reason=NoSummaryReason.EMPTY)
    return ExtentSummary(
        min=_extent_value(min_, data_type),
        max=_extent_value(max_, data_type),
        null_count=n_rows - n_values,
    )


def _summarize_boolean(execute: Callable[[Executable], Result], column: Column) -> FieldSummary:
    counts: dict[bool | None, int] = {
        value: count for value, count in execute(select(column, func.count()).group_by(column))
    }
    if not counts:
        return NoSummary(reason=NoSummaryReason.EMPTY)
    return BooleanSummary(
        true_count=counts.get(True, 0), false_count=counts.get(False, 0), null_count=counts.get(None, 0)
    )


def _extent_value(value: object, data_type: DataType) -> int | float | str | None:
    """Converts a min or max to its JSON form, as described on ExtentValue."""
    if value is None or isinstance(value, str):
        # Google Sheets data sources may return dates as strings.
        return value
    if isinstance(value, date):  # Includes datetime.
        return value.isoformat()
    if isinstance(value, (int, float, Decimal)):
        match data_type:
            case DataType.BIGINT:
                return str(int(value))
            case DataType.INTEGER:
                return int(value)
            case _:
                # Postgres double precision and numeric allow NaN and Infinity, which JSON cannot represent.
                as_float = float(value)
                return as_float if math.isfinite(as_float) else None
    raise TypeError(f"Unexpected {type(value).__name__} value for a {data_type} field.")
