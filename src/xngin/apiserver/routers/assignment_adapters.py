"""Bridges our API types with assignment logic that operates on DataFrames."""

import decimal
import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pydantic_core
from pandas import DataFrame
from psycopg.types.json import Jsonb
from sqlalchemy import Table, insert
from sqlalchemy.orm import Session

from xngin.apiserver.routers.common_api_types import BalanceCheck, StrataTypedDict
from xngin.apiserver.sql.queries import with_driver_connection
from xngin.apiserver.sqla import tables
from xngin.ops import performance
from xngin.stats.assignment import AssignmentResult, assign_treatment_and_check_balance
from xngin.stats.balance import BalanceResult


class RowProtocol(Protocol):
    """Minimal methods to approximate a sqlalchemy.engine.row.Row for testing."""

    @property
    def _mapping(self) -> Mapping[str, Any]:
        """https://docs.sqlalchemy.org/en/20/core/connections.html#sqlalchemy.engine.Row._mapping"""
        ...


def _is_present_scalar(value: object) -> bool:
    """Return whether a scalar should be serialized or rendered as "NA".

    This is much faster than pd.notna and equivalent for our use cases.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return False
    if isinstance(value, float) or type(value) is decimal.Decimal:
        return not math.isnan(value)
    return True


def make_balance_check(balance_result: BalanceResult | None, fstat_thresh: float) -> BalanceCheck | None:
    """Convert stats lib's BalanceResult to our API's BalanceCheck."""
    if balance_result is None:
        return None

    return BalanceCheck(
        f_statistic=np.round(balance_result.f_statistic, 9),
        numerator_df=round(balance_result.numerator_df),
        denominator_df=round(balance_result.denominator_df),
        p_value=np.round(balance_result.f_pvalue, 9),
        balance_ok=bool(balance_result.f_pvalue > fstat_thresh),
    )


def assign_treatments_with_balance(
    sa_table: Table,
    data: Sequence[RowProtocol],
    stratum_cols: list[str],
    id_col: str,
    n_arms: int,
    quantiles: int = 4,
    random_state: int | None = None,
    arm_weights: list[float] | None = None,
    cluster_col: str | None = None,
) -> AssignmentResult:
    """
    Perform stratified random assignment and balance checking.

    Does lightweight preprocessing of the input data for use by our stats library.

    Args:
        sa_table: sqlalchemy table representation used for type info
        data: sqlalchemy result set of Rows representing units to be assigned
        stratum_cols: List of column names to stratify on
        id_col: Name of column containing unit identifiers
        n_arms: Number of treatment arms
        quantiles: number of buckets to use for stratification of numerics
        random_state: Random seed for reproducibility
        arm_weights: Optional list of weights (summing to 100) for unbalanced arm allocation
        cluster_col: Optional cluster identifier column. When set, assignment is at cluster level.

    Returns:
        AssignmentResult containing assignments and balance check results
    """
    # Convert SQLAlchemy data to DataFrame
    df = DataFrame(data)

    # Extract Decimal column names from SQLAlchemy table and convert to float.
    # (Decimals are possible if the Table was created with SA's autoload instead of cursor).
    # Only selected columns are asked for their Python type: some types, such as the STRUCT of a BigQuery RECORD,
    # have none.
    if decimals := [c.name for c in sa_table.columns if c.name in df and c.type.python_type is decimal.Decimal]:
        df[decimals] = df[decimals].astype(float)

    # Call the core assignment function
    return assign_treatment_and_check_balance(
        df=df,
        stratum_cols=stratum_cols,
        id_col=id_col,
        n_arms=n_arms,
        quantiles=quantiles,
        random_state=random_state,
        arm_weights=arm_weights,
        cluster_col=cluster_col,
    )


def bulk_insert_arm_assignments(
    xngin_session: Session,
    experiment_id: str,
    arm_ids: list[str],
    participant_id_col: str,
    data: Sequence[RowProtocol],
    assignments: AssignmentResult,
    cluster_key_col: str | None = None,
) -> None:
    """Bulk insert arm assignments into the database via COPY.

    Args:
        xngin_session: sqlalchemy session
        experiment_id: Database ID of the experiment
        arm_ids: Database ID of each treatment arm, ordered by arm index used in assignment.
        participant_id_col: Name of column in `data` containing participant identifiers
        cluster_key_col: Optional column in `data` containing cluster identifiers
        data: sqlalchemy result set of Rows representing units to be assigned
        assignments: AssignmentResult containing assignments and balance check results. AssignmentResult.arm_pop
          indexes are parallel to indexes on arm_ids.
    """
    with performance.timing("_bulk_insert"):
        _bulk_insert(
            xngin_session=xngin_session,
            experiment_id=experiment_id,
            arm_ids=arm_ids,
            participant_id_col=participant_id_col,
            cluster_key_col=cluster_key_col,
            data=data,
            assignments=assignments,
        )

    arm_stats_rows = []
    for i, arm_id in enumerate(arm_ids):
        stats_row: dict[str, int | str] = {"arm_id": arm_id, "population": int(assignments.arm_pop[i])}
        if assignments.arm_cluster_pop is not None:
            stats_row["cluster_count"] = int(assignments.arm_cluster_pop[i])
        arm_stats_rows.append(stats_row)
    xngin_session.execute(insert(tables.ArmStats).values(arm_stats_rows))


_EMPTY_STRATA_JSONB = Jsonb([], dumps=lambda _: b"[]")


def _bulk_insert(
    *,
    xngin_session: Session,
    experiment_id: str,
    arm_ids: list[str],
    participant_id_col: str,
    data: Sequence[RowProtocol],
    assignments: AssignmentResult,
    cluster_key_col: str | None = None,
) -> None:
    """Write arm assignments in bulk via COPY on the session's driver connection."""
    stratum_cols = assignments.stratum_cols

    if cluster_key_col is None:
        copy_sql = "COPY arm_assignments (experiment_id, participant_id, arm_id, strata) FROM STDIN"
        copy_types = ["text", "text", "text", "jsonb"]
    else:
        copy_sql = "COPY arm_assignments (experiment_id, participant_id, cluster_key, arm_id, strata) FROM STDIN"
        copy_types = ["text", "text", "text", "text", "jsonb"]

    with (
        with_driver_connection(xngin_session) as driver_conn,
        driver_conn.cursor() as cursor,
        cursor.copy(copy_sql) as copy,
    ):
        copy.set_types(copy_types)
        for treatment_assignment, row in zip(assignments.treatment_ids, data, strict=True):
            row_mapping = row._mapping

            if stratum_cols:
                # Output the participant's strata values as seen at this time of assignment.
                # StrataTypedDict avoids the runtime overhead of Pydantic.
                strata: list[StrataTypedDict] = [
                    {
                        "field_name": column,
                        "strata_value": str(row_mapping[column]) if _is_present_scalar(row_mapping[column]) else "NA",
                    }
                    for column in stratum_cols
                ]
                strata_jsonb = Jsonb(strata, dumps=pydantic_core.to_json)
            else:
                strata_jsonb = _EMPTY_STRATA_JSONB

            arm_id = arm_ids[treatment_assignment]
            participant_id = str(row_mapping[participant_id_col])
            if cluster_key_col is None:
                copy.write_row((experiment_id, participant_id, arm_id, strata_jsonb))
            else:
                copy.write_row((
                    experiment_id,
                    participant_id,
                    str(row_mapping[cluster_key_col]),
                    arm_id,
                    strata_jsonb,
                ))
