from collections.abc import Sequence
from typing import Any

import sqlalchemy
from sqlalchemy import ColumnElement, Select, Table, and_, or_, select, text

from xngin.apiserver.routers.common_api_types import Filter
from xngin.apiserver.routers.common_enums import DataType, Relation
from xngin.apiserver.routers.experiments.property_filters import ParsedFilterValue, validate_filter_value
from xngin.db_extensions import custom_functions


def create_one_filter(filter_: Filter, sa_table: sqlalchemy.Table) -> ColumnElement[bool]:
    """Converts a Filter into a SQLAlchemy filter."""
    return create_filter(sa_table.columns[filter_.field_name], filter_)


def create_query_filters(sa_table: sqlalchemy.Table, filters: list[Filter]) -> list[ColumnElement[bool]]:
    """Converts a list of Filter into a list of SQLAlchemy filters."""
    return [create_one_filter(filter_, sa_table) for filter_ in filters]


def general_excludes_filter(col: sqlalchemy.Column, value: Sequence[ParsedFilterValue]) -> ColumnElement[bool]:
    if None in value:
        non_null_list = [v for v in value if v is not None]
        if len(non_null_list) == 0:
            return col.is_not(sqlalchemy.null())
        return and_(
            col.is_not(sqlalchemy.null()),
            col.not_in(non_null_list),
        )
    # Else if we didn't explicitly exclude NULL, explicitly include it now
    return or_(
        col.is_(None),
        col.not_in(value),
    )


def general_includes_filter(col: sqlalchemy.Column, value: Sequence[ParsedFilterValue]) -> ColumnElement[bool]:
    if None in value:
        non_null_list = [v for v in value if v is not None]
        if len(non_null_list) == 0:
            return col.is_(sqlalchemy.null())
        return or_(
            col.is_(sqlalchemy.null()),
            col.in_(non_null_list),
        )
    return col.in_(value)


def create_between_filter(col: sqlalchemy.Column, values: Sequence[ParsedFilterValue]) -> ColumnElement[bool]:
    """Helper function to create a BETWEEN SQLAlchemy filter expression.

    Args:
        col: SQLAlchemy column to filter on
        values: Tuple of (left, right) or (left, right, None). None indicates NULL inclusion.
    """
    match values:
        case (left, None):
            return col >= left
        case (None, right):
            return col <= right
        case (left, right):
            return col.between(left, right)
        case (left, None, None):
            return or_(col >= left, col.is_(sqlalchemy.null()))
        case (None, right, None):
            return or_(col <= right, col.is_(sqlalchemy.null()))
        case (left, right, None):
            return or_(col.between(left, right), col.is_(sqlalchemy.null()))
        case _:
            raise RuntimeError("Bug: invalid filter.")


def create_filter(col: sqlalchemy.Column, filter_: Filter) -> ColumnElement[bool]:
    """Converts a single Filter to a sqlalchemy filter."""
    parsed_values = [
        validate_filter_value(filter_.field_name, value, DataType.match(col.type)) for value in filter_.value
    ]
    match filter_.relation:
        case Relation.BETWEEN:
            return create_between_filter(col, parsed_values)
        case Relation.EXCLUDES if isinstance(col.type, sqlalchemy.Boolean):
            return and_(*[col.is_not(value) if value is not None else col.is_not(None) for value in parsed_values])
        case Relation.EXCLUDES:
            return general_excludes_filter(col, parsed_values)
        case Relation.INCLUDES if isinstance(col.type, sqlalchemy.Boolean):
            return or_(*[col.is_(value) if value is not None else col.is_(None) for value in parsed_values])
        case Relation.INCLUDES:
            return general_includes_filter(col, parsed_values)
        case _:
            raise RuntimeError("Bug: invalid Filter.")


def create_inspect_table_from_cursor_query(table_name: str, schema_name: str | None = None) -> sqlalchemy.Select:
    """Returns a zero-row SELECT used to read column metadata via cursor.description (driver-dependent).

    Postgres and Redshift check SELECT privilege before executing even a zero-row query, so running it also tells
    whether the role may read the table.

    SQLAlchemy's identifier quoting is used to prevent SQL injection attacks.
    """
    table = Table(table_name, sqlalchemy.MetaData(), schema=schema_name)
    return select(text("*")).select_from(table).limit(0)


def _resolve_columns(sa_table: Table, select_columns: set[str]) -> list[ColumnElement]:
    """Resolves a set of column names to their SQLAlchemy columns, sorted by name for stable generated SQL."""
    if not select_columns:
        raise ValueError("select_columns must have at least one item.")

    columns: list[ColumnElement] = []
    for col in sorted(select_columns):  # sort for stable generated sql
        if col not in sa_table.c:
            raise ValueError(f"Column {col} not found in schema.")
        columns.append(sa_table.c[col])
    return columns


def compose_query(sa_table: Table, select_columns: set[str], filters: list[ColumnElement], desired_n: int):
    """Builds a query to fetch rows from a list of filters and a set of column names to select."""
    columns = _resolve_columns(sa_table, select_columns)
    return select(*columns).filter(*filters).order_by(custom_functions.Random(sa_table=sa_table)).limit(desired_n)


def _get_cluster_column(sa_table: Table, cluster_key: str) -> ColumnElement:
    # Checked here rather than by _resolve_columns() because the cluster column need not be among the selected columns.
    if cluster_key not in sa_table.c:
        raise ValueError(f"Column {cluster_key} not found in schema.")
    return sa_table.c[cluster_key]


def compose_eligible_clusters_query(sa_table: Table, filters: list[ColumnElement], cluster_key: str) -> Select[Any]:
    """Builds a query for the distinct cluster IDs, in order, that have at least one row matching ``filters``."""
    cluster_col = _get_cluster_column(sa_table, cluster_key)
    # Label the column so callers can read it as row.cluster_key whatever the warehouse calls it, e.g. a dotted
    # BigQuery RECORD sub-field.
    return select(cluster_col.label("cluster_key")).filter(*filters).group_by(cluster_col).order_by(cluster_col)


def compose_cluster_members_query(
    sa_table: Table,
    select_columns: set[str],
    filters: list[ColumnElement],
    cluster_key: str,
    cluster_ids: Sequence[object],
) -> Select[Any]:
    """Builds a query for the rows matching ``filters`` that belong to one of the ``cluster_ids``."""
    cluster_col = _get_cluster_column(sa_table, cluster_key)
    columns = _resolve_columns(sa_table, select_columns)
    # Re-apply ``filters``: a sampled cluster can also contain rows that don't match them.
    return select(*columns).filter(*filters, cluster_col.in_(cluster_ids))
