import enum
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import assert_never

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from pandas import DataFrame
from psycopg import sql
from sqlalchemy import Integer, Select, Table, func, select, update
from sqlalchemy.dialects.postgresql import array as pg_array
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.orm.exc import NoResultFound

from xngin.apiserver import constants, flags
from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.dwh.inspection_types import FieldDescriptor, ParticipantsSchema
from xngin.apiserver.exceptions_common import LateValidationError
from xngin.apiserver.routers.assignment_adapters import (
    RowProtocol,
    assign_treatments_with_balance,
    bulk_insert_arm_assignments,
    make_balance_check,
)
from xngin.apiserver.routers.common_api_types import (
    AnyFrequentistDesignSpec,
    Arm,
    ArmAnalysis,
    ArmBandit,
    ArmSize,
    Assignment,
    AssignSummary,
    BalanceCheck,
    BanditExperimentAnalysisResponse,
    CMABExperimentSpec,
    CreateExperimentRequest,
    CreateExperimentResponse,
    DesignSpecMetricRequest,
    Filter,
    FreqExperimentAnalysisResponse,
    GetExperimentResponse,
    GetParticipantAssignmentResponse,
    ListExperimentsResponse,
    MABDwhExperimentSpec,
    MABExperimentSpec,
    MetricAnalysis,
    OnlineAssignmentWithFiltersRequest,
    OnlineFrequentistExperimentSpec,
    ParticipantProperty,
    PreassignedFrequentistExperimentSpec,
    SampleCall,
    SampleCalls,
    UpdateBanditArmOutcomeRequest,
)
from xngin.apiserver.routers.common_enums import (
    DataType,
    DataTypeStorageClass,
    ExperimentState,
    ExperimentsType,
    LikelihoodTypes,
    PriorTypes,
    Relation,
    StopAssignmentReason,
    UpdateTypeBeta,
    UpdateTypeNormal,
)
from xngin.apiserver.routers.experiments.experiments_common_csv import get_experiment_assignments_impl
from xngin.apiserver.routers.experiments.property_filters import passes_filters, validate_filter_value
from xngin.apiserver.routers.preloads import (
    EXPERIMENT_ARMS_WITH_STATS,
    EXPERIMENT_FIELDS_WITH_FILTERS,
    EXPERIMENT_WEBHOOKS_AND_CONTEXTS,
    build_preload_options,
)
from xngin.apiserver.settings import DatasourceConfig, GoogleSheetsDsn
from xngin.apiserver.sql.queries import stream
from xngin.apiserver.sqla import tables
from xngin.apiserver.storage.storage_format_converters import ExperimentStorageConverter
from xngin.apiserver.webhooks.webhook_types import ExperimentCreatedWebhookBody
from xngin.apiserver.worker.tq.task_payload_types import WEBHOOK_OUTBOUND_TASK_TYPE, WebhookOutboundTask
from xngin.events.experiment_created import ExperimentCreatedEvent
from xngin.stats.analysis import analyze_experiment as analyze_freq_experiment
from xngin.stats.assignment import AssignmentResult
from xngin.stats.bandit_analysis import analyze_experiment as analyze_bandit_experiment
from xngin.stats.bandit_sampling import DEFAULT_LLHOOD_SD, OutcomeSums, estimate_llhood_sd
from xngin.stats.bandit_sampling import choose_arm as choose_bandit_arm
from xngin.stats.bandit_sampling import update_arm as update_bandit_arm
from xngin.stats.stats_errors import StatsAnalysisError, StatsNoParticipantsError

ASSIGNMENT_STREAM_FETCH_SIZE_ROWS = 16_384


class ExperimentsAssignmentError(Exception):
    """Wrapper for errors raised by our xngin.apiserver.routers.experiments_common module."""


class MismatchedExperimentTypeError(Exception):
    """Error raised when an experiment type is mismatched with the expected type, caused by developer error."""


class CommitExperimentResult(enum.StrEnum):
    COMMITTED = "committed"
    INVALID_STATE = "invalid_state"


class AbandonExperimentResult(enum.StrEnum):
    ABANDONED = "abandoned"
    INVALID_STATE = "invalid_state"


def make_schema_from_experiment(experiment: tables.Experiment) -> ParticipantsSchema | None:
    """Build a ParticipantsSchema from stored experiment fields."""
    if experiment.experiment_type not in {ExperimentsType.FREQ_ONLINE.value, ExperimentsType.FREQ_PREASSIGNED.value}:
        return None

    uid = experiment.unique_id_field()
    table_name = experiment.datasource_table
    if uid is None or table_name is None:
        return None

    schema: dict[str, FieldDescriptor] = {}
    for ef in experiment.experiment_fields:
        fd = schema.get(ef.field_name)
        if fd is None:
            fd = FieldDescriptor(field_name=ef.field_name, data_type=DataType(ef.data_type))
            schema[ef.field_name] = fd
        if ef.is_unique_id:
            fd.is_unique_id = True
        if ef.is_primary_metric or ef.metric_pct_change is not None or ef.metric_target is not None:
            fd.is_metric = True
        if ef.experiment_filters:
            fd.is_filter = True
        if ef.is_strata:
            fd.is_strata = True

    return ParticipantsSchema(
        table_name=table_name,
        fields=list(sorted(schema.values(), key=lambda x: x.field_name)),
    )


def fetch_fields_or_raise(
    dwh: DwhSession,
    design_spec: AnyFrequentistDesignSpec,
) -> dict[str, DataType]:
    """Inspect an explicit table/primary_key experiment request and return field metadata.

    Returns: Field name => datatype map.
    Raises: LateValidationError if any fields used in the request are not found, invalid for a
    certain use, or if filter values are invalid for the field type.
    """
    sa_table = dwh.inspect_table(design_spec.table_name)
    return convert_table_to_fields_or_raise(sa_table, design_spec)


def fetch_mab_dwh_fields_or_raise(
    dwh: DwhSession,
    design_spec: MABDwhExperimentSpec,
) -> dict[str, DataType]:
    """Inspect the DWH table referenced by a MAB-DWH design spec and return field metadata
    for the primary_key and target_field_name columns.

    Returns: Field name => datatype map (covering primary_key and target_field_name only).
    Raises: LateValidationError if either column is missing from the table.
    """
    sa_table = dwh.inspect_table(design_spec.table_name)

    referenced_fields_and_types = _resolve_referenced_field_types(
        sa_table, {design_spec.primary_key, design_spec.target_field_name}
    )

    target_type = referenced_fields_and_types[design_spec.target_field_name]
    if not target_type.is_supported_as_metric():
        raise LateValidationError(
            f"Invalid target field '{design_spec.target_field_name}' of type {target_type.value}. "
            "Only boolean or numeric data types are supported as targets."
        )

    return referenced_fields_and_types


def _resolve_referenced_field_types(table: Table, referenced_fields: set[str]) -> dict[str, DataType]:
    """Map each referenced column name to its supported DataType in a pre-inspected table.

    Raises: LateValidationError if any referenced field is missing from the table (or present
    but of an unsupported data type).
    """
    schema_supported_fields_map: dict[str, DataType] = {}
    for column in table.columns.values():
        data_type = DataType.match(column.type)
        if data_type.is_supported():
            schema_supported_fields_map[column.name] = data_type

    referenced_fields_and_types = {
        field_name: schema_supported_fields_map[field_name]
        for field_name in referenced_fields
        if field_name in schema_supported_fields_map
    }

    missing_fields = referenced_fields - referenced_fields_and_types.keys()
    if missing_fields:
        raise LateValidationError(
            f"Your request refers to columns that do not exist in the table: {', '.join(sorted(missing_fields))}"
        )
    return referenced_fields_and_types


def _validate_metrics_and_filters_or_raise(
    referenced_fields_and_types: dict[str, DataType],
    metrics: Sequence[DesignSpecMetricRequest],
    filters: Sequence[Filter],
) -> None:
    """Check metric columns are usable as metrics and that filter values suit their column type.

    Shared by the experiment-creation and power-check validation paths so the two cannot drift.

    Raises: LateValidationError if a metric column is not boolean or numeric, or if a filter value
    is invalid for its field type.
    """
    bad_metric_types = [
        m.field_name for m in metrics if not referenced_fields_and_types[m.field_name].is_supported_as_metric()
    ]
    if bad_metric_types:
        raise LateValidationError(
            f"Invalid metric field(s): ({', '.join(bad_metric_types)}). "
            "Only boolean or numeric data types are supported as metrics."
        )

    for filter_ in filters:
        field_type = referenced_fields_and_types[filter_.field_name]
        for value in filter_.value:
            validate_filter_value(filter_.field_name, value, field_type)


def convert_table_to_fields_or_raise(table: Table, design_spec: AnyFrequentistDesignSpec) -> dict[str, DataType]:
    """Helper to fetch_fields_or_raise that operates on a pre-inspected SQLAlchemy table."""
    referenced_fields = {
        *[metric.field_name for metric in design_spec.metrics],
        *[filter_.field_name for filter_ in design_spec.filters],
        *[stratum.field_name for stratum in design_spec.strata],
        design_spec.primary_key,
    }
    if isinstance(design_spec, PreassignedFrequentistExperimentSpec) and design_spec.cluster_key is not None:
        referenced_fields.add(design_spec.cluster_key)

    referenced_fields_and_types = _resolve_referenced_field_types(table, referenced_fields)
    _validate_metrics_and_filters_or_raise(referenced_fields_and_types, design_spec.metrics, design_spec.filters)

    return referenced_fields_and_types


def validate_power_fields_or_raise(
    table: Table,
    *,
    metrics: list[DesignSpecMetricRequest],
    filters: list[Filter],
    cluster_key: str | None = None,
) -> dict[str, DataType]:
    referenced_fields = {
        *[metric.field_name for metric in metrics],
        *[filter_.field_name for filter_ in filters],
    }
    if cluster_key is not None:
        referenced_fields.add(cluster_key)

    referenced_fields_and_types = _resolve_referenced_field_types(table, referenced_fields)
    _validate_metrics_and_filters_or_raise(referenced_fields_and_types, metrics, filters)

    return referenced_fields_and_types


def create_experiment_impl(
    request: CreateExperimentRequest,
    datasource: tables.Datasource,
    xngin_session: Session,
    stratify_on_metrics: bool,
    random_state: int | None,
    validated_webhooks: list[tables.Webhook],
) -> CreateExperimentResponse:
    if isinstance(datasource.get_config().dwh, GoogleSheetsDsn) and not isinstance(
        request.design_spec, PreassignedFrequentistExperimentSpec
    ):
        raise LateValidationError("Google Sheets supports preassigned A/B experiments only.")
    match request.design_spec:
        case PreassignedFrequentistExperimentSpec():
            preassigned_spec = request.design_spec
            cluster_key = preassigned_spec.cluster_key
            desired_n = preassigned_spec.desired_n
            desired_n_clusters = preassigned_spec.desired_n_clusters

            table_name = preassigned_spec.table_name
            primary_key = preassigned_spec.primary_key

            # Get participants and their schema info from the client dwh.
            # Only fetch the columns we might need for stratified random assignment.
            metric_names = [m.field_name for m in request.design_spec.metrics]
            strata_names = [s.field_name for s in request.design_spec.strata]
            stratum_cols = strata_names + metric_names if stratify_on_metrics else strata_names
            select_columns = {*stratum_cols, primary_key}
            eligibility_filters = request.design_spec.filters

            # One-time mode: only assign participants with a null value for the metric. It is validated to be
            # primary-only, so at most one null filter is added.
            primary_metric = request.design_spec.metrics[0]
            if primary_metric.use_one_time_metric:
                eligibility_filters = [
                    *eligibility_filters,
                    Filter(field_name=primary_metric.field_name, relation=Relation.INCLUDES, value=[None]),
                ]

            if cluster_key is not None:
                select_columns.add(cluster_key)
                eligibility_filters = [
                    *eligibility_filters,
                    Filter(field_name=cluster_key, relation=Relation.EXCLUDES, value=[None]),
                ]

            ds_config = datasource.get_config()
            with DwhSession.open(ds_config.dwh) as dwh:
                # Validate first so a bad field name fails before the participants query. Both share
                # one inspection of the table.
                field_type_map = fetch_fields_or_raise(dwh, preassigned_spec)
                if cluster_key is not None:
                    assert desired_n_clusters is not None  # covered by CreateExperimentRequest validation
                    result = dwh.get_clusters_of_participants(
                        table_name,
                        select_columns=select_columns,
                        filters=eligibility_filters,
                        desired_n_clusters=desired_n_clusters,
                        cluster_key=cluster_key,
                        random_state=random_state,
                    )
                else:
                    assert desired_n is not None  # covered by CreateExperimentRequest validation
                    result = dwh.get_participants(
                        table_name,
                        select_columns=select_columns,
                        filters=eligibility_filters,
                        n=desired_n,
                    )
                sa_table, participants = result.sa_table, result.participants

            # One-time mode can only assign the rows where the primary metric is still null. Block creation when
            # there are fewer of those than requested rather than silently running a smaller experiment.
            if primary_metric.use_one_time_metric and desired_n is not None and len(participants) < desired_n:
                raise LateValidationError(
                    f"Cannot create the experiment because only {len(participants)} participants have no value "
                    f'for "{primary_metric.field_name}", fewer than the desired sample size of {desired_n}. '
                    "Turn off one-time mode to sample from all participants, or adjust your filters to include "
                    "more participants with no value."
                )

            if not participants:
                raise LateValidationError("Preassigned experiments must have eligible participants data")

            return create_preassigned_experiment_impl(
                request=request,
                datasource_id=datasource.id,
                organization_id=datasource.organization_id,
                dwh_sa_table=sa_table,
                dwh_participants=participants,
                random_state=random_state,
                xngin_session=xngin_session,
                stratify_on_metrics=stratify_on_metrics,
                validated_webhooks=validated_webhooks,
                field_type_map=field_type_map,
            )

        case OnlineFrequentistExperimentSpec():
            online_spec = request.design_spec
            with DwhSession.open(datasource.get_config().dwh) as dwh:
                field_type_map = fetch_fields_or_raise(dwh, online_spec)

            return create_freq_online_experiment_impl(
                request=request,
                datasource_id=datasource.id,
                organization_id=datasource.organization_id,
                xngin_session=xngin_session,
                validated_webhooks=validated_webhooks,
                field_type_map=field_type_map,
            )

        case MABDwhExperimentSpec():
            with DwhSession.open(datasource.get_config().dwh) as dwh:
                field_type_map = fetch_mab_dwh_fields_or_raise(dwh, request.design_spec)
            return create_bandit_online_experiment_impl(
                xngin_session=xngin_session,
                organization_id=datasource.organization_id,
                validated_webhooks=validated_webhooks,
                request=request,
                datasource_id=datasource.id,
                field_type_map=field_type_map,
            )

        case MABExperimentSpec() | CMABExperimentSpec():
            return create_bandit_online_experiment_impl(
                xngin_session=xngin_session,
                organization_id=datasource.organization_id,
                validated_webhooks=validated_webhooks,
                request=request,
                datasource_id=datasource.id,
            )

        case _:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid experiment type: {request.design_spec.experiment_type}",
            )


def create_preassigned_experiment_impl(
    request: CreateExperimentRequest,
    *,
    datasource_id: str,
    organization_id: str,
    dwh_sa_table: Table,
    dwh_participants: Sequence[RowProtocol],
    random_state: int | None,
    xngin_session: Session,
    stratify_on_metrics: bool,
    validated_webhooks: list[tables.Webhook],
    field_type_map: dict[str, DataType],
) -> CreateExperimentResponse:
    """Create a frequentist preassigned experiment and persist it to the database."""

    design_spec = request.design_spec
    if not isinstance(design_spec, PreassignedFrequentistExperimentSpec):
        raise MismatchedExperimentTypeError(f"can't create preassigned exp of type: {design_spec.experiment_type}")

    unique_id_name = design_spec.primary_key

    metric_names = [m.field_name for m in design_spec.metrics]
    strata_names = [s.field_name for s in design_spec.strata]
    stratum_cols = strata_names + metric_names if stratify_on_metrics else strata_names

    # Check for unique participant IDs after filtering
    seen_participant_ids = set()
    for participant in dwh_participants:
        participant_id = getattr(participant, unique_id_name)
        if participant_id in seen_participant_ids:
            raise LateValidationError(f"Duplicate participant ID found after filtering: '{participant_id}'.")
        seen_participant_ids.add(participant_id)

    arm_weights = design_spec.get_validated_arm_weights()

    # Do the raw assignment first so we can store the balance check with the experiment.
    assignment_result = assign_treatments_with_balance(
        sa_table=dwh_sa_table,
        data=dwh_participants,
        stratum_cols=stratum_cols,
        id_col=unique_id_name,
        n_arms=len(design_spec.arms),
        quantiles=4,
        random_state=random_state,
        arm_weights=arm_weights,
        cluster_col=design_spec.cluster_key,
    )
    balance_check = make_balance_check(assignment_result.balance_result, design_spec.fstat_thresh)

    experiment_converter = ExperimentStorageConverter.init_from_components(
        datasource_id=datasource_id,
        organization_id=organization_id,
        design_spec=design_spec,
        state=ExperimentState.ASSIGNED,
        stopped_assignments_at=datetime.now(UTC),
        stopped_assignments_reason=StopAssignmentReason.PREASSIGNED,
        balance_check=balance_check,
        power_analyses=request.power_analyses,
        field_type_map=field_type_map,
    )
    experiment = experiment_converter.get_experiment()
    # Associate webhooks with the experiment
    for webhook in validated_webhooks:
        experiment.webhooks.append(webhook)
    xngin_session.add(experiment)

    xngin_session.flush()  # Flush to get ids

    bulk_insert_arm_assignments(
        xngin_session=xngin_session,
        experiment_id=experiment.id,
        arm_ids=[arm.id for arm in experiment.arms],
        participant_id_col=unique_id_name,
        cluster_key_col=design_spec.cluster_key,
        data=dwh_participants,
        assignments=assignment_result,
    )

    assign_summary = convert_assignment_results_to_assign_summary(experiment.arms, assignment_result, balance_check)
    webhook_ids = [webhook.id for webhook in validated_webhooks]
    return experiment_converter.get_create_experiment_response(assign_summary, webhook_ids)


def create_freq_online_experiment_impl(
    request: CreateExperimentRequest,
    *,
    datasource_id: str,
    organization_id: str,
    xngin_session: Session,
    validated_webhooks: list[tables.Webhook],
    field_type_map: dict[str, DataType],
) -> CreateExperimentResponse:
    """Create a frequentist online experiment and persist it to the database."""
    design_spec = request.design_spec
    if not isinstance(design_spec, OnlineFrequentistExperimentSpec):
        raise MismatchedExperimentTypeError(f"Can't create freq online exp of type: {design_spec.experiment_type}")

    experiment_converter = ExperimentStorageConverter.init_from_components(
        datasource_id=datasource_id,
        organization_id=organization_id,
        design_spec=design_spec,
        field_type_map=field_type_map,
    )
    experiment = experiment_converter.get_experiment()
    # Associate webhooks with the experiment
    for webhook in validated_webhooks:
        experiment.webhooks.append(webhook)
    xngin_session.add(experiment)

    xngin_session.flush()

    # Online experiments start with no assignments.
    empty_assign_summary = AssignSummary(
        balance_check=None,
        sample_size=0,
        arm_sizes=[ArmSize(arm=Arm(arm_id=arm.id, arm_name=arm.name), size=0) for arm in experiment.arms],
    )
    webhook_ids = [webhook.id for webhook in validated_webhooks]
    return experiment_converter.get_create_experiment_response(empty_assign_summary, webhook_ids)


def create_bandit_online_experiment_impl(
    xngin_session: Session,
    organization_id: str,
    validated_webhooks: list[tables.Webhook],
    request: CreateExperimentRequest,
    datasource_id: str,
    field_type_map: dict[str, DataType] | None = None,
) -> CreateExperimentResponse:
    """Create a bandit experiment and persist it to the database."""
    design_spec = request.design_spec
    match design_spec:
        case MABExperimentSpec() | CMABExperimentSpec():
            pass
        case MABDwhExperimentSpec():
            target_type = DataType(field_type_map[design_spec.target_field_name]) if field_type_map else None
            if target_type == DataType.BOOLEAN and design_spec.reward_type != LikelihoodTypes.BERNOULLI:
                raise LateValidationError("Target field type BOOLEAN is only compatible with reward_type 'binary'.")

            if (
                target_type
                and DataType.is_numeric_type(target_type)
                and design_spec.reward_type != LikelihoodTypes.NORMAL
            ):
                raise LateValidationError(
                    f"Target field {target_type} is only compatible with reward_type 'real-valued'."
                )

        case _:
            raise MismatchedExperimentTypeError(f"can't create bandit exp of type: {design_spec.experiment_type}")

    experiment_converter = ExperimentStorageConverter.init_from_components(
        datasource_id=datasource_id,
        organization_id=organization_id,
        design_spec=design_spec,
        field_type_map=field_type_map,
    )
    experiment = experiment_converter.get_experiment()
    # Associate webhooks with the experiment
    for webhook in validated_webhooks:
        experiment.webhooks.append(webhook)
    xngin_session.add(experiment)

    xngin_session.flush()

    # Online experiments start with no assignments.
    empty_assign_summary = AssignSummary(
        balance_check=None,
        sample_size=0,
        arm_sizes=[ArmSize(arm=Arm(arm_id=arm.id, arm_name=arm.name), size=0) for arm in experiment.arms],
    )
    webhook_ids = [webhook.id for webhook in validated_webhooks]
    return experiment_converter.get_create_experiment_response(empty_assign_summary, webhook_ids)


def commit_experiment_impl(xngin_session: Session, experiment: tables.Experiment) -> CommitExperimentResult:
    is_google_sheets = isinstance(experiment.datasource.get_config().dwh, GoogleSheetsDsn)
    if is_google_sheets:
        # Lock the row so concurrent commits run one at a time: the second sees COMMITTED and
        # returns, instead of also checking Google for a tab and creating a duplicate.
        experiment = xngin_session.scalars(
            select(tables.Experiment)
            .where(tables.Experiment.id == experiment.id)
            .options(
                selectinload(tables.Experiment.datasource),
                selectinload(tables.Experiment.webhooks),
                selectinload(tables.Experiment.experiment_fields),
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        ).one()

    if experiment.state == ExperimentState.COMMITTED:
        return CommitExperimentResult.COMMITTED
    if experiment.state != ExperimentState.ASSIGNED:
        return CommitExperimentResult.INVALID_STATE

    if is_google_sheets:
        uid = experiment.unique_id_field()
        if not uid or not experiment.datasource_table:
            raise LateValidationError("A Google Sheets experiment needs a participant ID and spreadsheet tab.")
        assignments = {
            assignment["participant_id"]: assignment["arm_name"]
            for assignment in get_experiment_assignments_impl(xngin_session, experiment)
        }
        with DwhSession.open(experiment.datasource.get_config().dwh) as dwh:
            # The tab and the state are saved in the same DB transaction. A rollback
            # retains the source tab; a retry finds the owned tab by experiment ID.
            experiment.datasource_table = dwh.create_sheet_experiment_tab(
                source_tab_id=experiment.datasource_table,
                unique_id_field=uid.field_name,
                experiment_id=experiment.id,
                assignments=assignments,
                field_names={field.field_name for field in experiment.experiment_fields},
            )

    experiment.state = ExperimentState.COMMITTED

    experiment_id = experiment.id
    datasource = experiment.datasource
    webhooks = experiment.webhooks

    event = tables.Event(
        organization_id=datasource.organization_id,
        type=ExperimentCreatedEvent.TYPE,
    ).set_data(ExperimentCreatedEvent(datasource_id=experiment.datasource_id, experiment_id=experiment_id))
    xngin_session.add(event)
    for webhook in webhooks:
        # If the organization has a webhook for experiment.created, enqueue a task for it.
        # In the future, this may be replaced by a standalone queuing service.
        if webhook.type == ExperimentCreatedEvent.TYPE:
            webhook_task = WebhookOutboundTask(
                organization_id=datasource.organization_id,
                url=webhook.url,
                body=ExperimentCreatedWebhookBody(
                    organization_id=datasource.organization_id,
                    datasource_id=datasource.id,
                    experiment_id=experiment_id,
                    experiment_url=f"{flags.XNGIN_PUBLIC_PROTOCOL}://{flags.XNGIN_PUBLIC_HOSTNAME}/v1/experiments/{experiment_id}",
                ).model_dump(),
                headers={constants.HEADER_WEBHOOK_TOKEN: webhook.auth_token} if webhook.auth_token else {},
            )
            task = tables.Task(
                task_type=WEBHOOK_OUTBOUND_TASK_TYPE,
                payload=webhook_task.model_dump(),
            )
            xngin_session.add(task)

    return CommitExperimentResult.COMMITTED


def abandon_experiment_impl(experiment: tables.Experiment):
    if experiment.state == ExperimentState.ABANDONED:
        return AbandonExperimentResult.ABANDONED
    if experiment.state != ExperimentState.ASSIGNED:
        return AbandonExperimentResult.INVALID_STATE

    experiment.state = ExperimentState.ABANDONED

    return AbandonExperimentResult.ABANDONED


def get_experiment_impl(experiment: tables.Experiment) -> GetExperimentResponse:
    """Builds the full experiment response. Requires Experiment.arms with Arm.stats to be preloaded."""
    converter = ExperimentStorageConverter(experiment)
    assign_summary = get_assign_summary(
        experiment.arms,
        experiment_type=ExperimentsType(experiment.experiment_type),
        balance_check=converter.get_balance_check(),
        include_cluster_counts=experiment.cluster_key_field() is not None,
    )
    webhook_ids = [webhook.id for webhook in experiment.webhooks]
    return converter.get_experiment_response(assign_summary, webhook_ids)


def list_organization_or_datasource_experiments_impl(
    xngin_session: Session,
    *,
    organization_id: str | None = None,
    datasource_id: str | None = None,
) -> ListExperimentsResponse:
    """
    List experiments for a given organization or datasource.
    If both are provided, datasource_id takes precedence.
    Raises ValueError if neither is provided.
    """

    preload_options = build_preload_options(
        preload=EXPERIMENT_WEBHOOKS_AND_CONTEXTS,
        nested_preload=[EXPERIMENT_ARMS_WITH_STATS, EXPERIMENT_FIELDS_WITH_FILTERS],
    )
    stmt = select(tables.Experiment).options(*preload_options)

    if datasource_id:
        stmt = stmt.where(tables.Experiment.datasource_id == datasource_id)
    elif organization_id:
        stmt = stmt.join(
            tables.Datasource,
            (tables.Experiment.datasource_id == tables.Datasource.id)
            & (tables.Datasource.organization_id == organization_id),
        )
    else:
        raise ValueError("Either datasource_id or organization_id must be provided")

    stmt = stmt.where(
        tables.Experiment.state.in_([
            ExperimentState.COMMITTED,
            ExperimentState.ASSIGNED,
        ])
    ).order_by(tables.Experiment.created_at.desc())

    experiments = xngin_session.scalars(stmt)
    items = []
    for e in experiments:
        converter = ExperimentStorageConverter(e)
        balance_check = converter.get_balance_check()
        assign_summary = get_assign_summary(
            e.arms,
            experiment_type=ExperimentsType(e.experiment_type),
            balance_check=balance_check,
            include_cluster_counts=e.cluster_key_field() is not None,
        )
        webhook_ids = [webhook.id for webhook in e.webhooks]
        items.append(converter.get_experiment_config(assign_summary, webhook_ids))
    return ListExperimentsResponse(items=items)


def get_existing_assignment_for_participant(
    xngin_session: Session,
    experiment_id: str,
    participant_id: str,
    experiment_type: str,
) -> Assignment | None:
    """Internal helper to look up an existing assignment for a participant.  Excludes strata.

    Returns: None if no assignment exists.
    """
    stmt: (
        Select[tuple[str, str | None, str, str, datetime]]
        | Select[
            tuple[
                str,
                str,
                str,
                datetime,
                list[float] | None,
                datetime | None,
                float | None,
                bool | None,
            ]
        ]
    )

    match experiment_type:
        case ExperimentsType.FREQ_ONLINE | ExperimentsType.FREQ_PREASSIGNED:
            stmt = (
                select(
                    tables.ArmAssignment.participant_id,
                    tables.ArmAssignment.cluster_key,
                    tables.Arm.id.label("arm_id"),
                    tables.Arm.name.label("arm_name"),
                    tables.ArmAssignment.created_at,
                )
                .join(
                    tables.ArmAssignment,
                    (tables.ArmAssignment.arm_id == tables.Arm.id)
                    & (tables.ArmAssignment.experiment_id == tables.Arm.experiment_id),
                )
                .filter(
                    tables.Arm.experiment_id == experiment_id,
                    tables.ArmAssignment.participant_id == participant_id,
                )
            )
        case ExperimentsType.MAB_ONLINE | ExperimentsType.MAB_ONLINE_DWH | ExperimentsType.CMAB_ONLINE:
            stmt = (
                select(
                    tables.Draw.participant_id,
                    tables.Draw.arm_id,
                    tables.Arm.name.label("arm_name"),
                    tables.Draw.created_at,
                    tables.Draw.context_vals,
                    tables.Draw.observed_at,
                    tables.Draw.outcome,
                    tables.Draw.autofailed_outcome,
                )
                .join(
                    tables.Arm,
                    (tables.Draw.arm_id == tables.Arm.id) & (tables.Draw.experiment_id == tables.Arm.experiment_id),
                )
                .filter(
                    tables.Arm.experiment_id == experiment_id,
                    tables.Draw.participant_id == participant_id,
                )
            )
        case _:
            raise ExperimentsAssignmentError(f"Invalid experiment type {experiment_type}")

    res = xngin_session.execute(stmt)
    existing_assignment = res.one_or_none()
    # If the participant already has an assignment for this experiment, return it.
    if existing_assignment:
        return Assignment(
            participant_id=existing_assignment.participant_id,
            cluster_key=existing_assignment.cluster_key if hasattr(existing_assignment, "cluster_key") else None,
            arm_id=existing_assignment.arm_id,
            arm_name=existing_assignment.arm_name,
            created_at=existing_assignment.created_at,
            strata=[],  # Strata are not included in this query
            observed_at=existing_assignment.observed_at if hasattr(existing_assignment, "observed_at") else None,
            outcome=existing_assignment.outcome if hasattr(existing_assignment, "outcome") else None,
            autofailed_outcome=existing_assignment.autofailed_outcome
            if hasattr(existing_assignment, "autofailed_outcome")
            else None,
            context_values=existing_assignment.context_vals if hasattr(existing_assignment, "context_vals") else None,
        )
    return None


def _participant_passes_filters(experiment: tables.Experiment, participant_props: list[ParticipantProperty]) -> bool:
    if not participant_props or experiment.experiment_type != ExperimentsType.FREQ_ONLINE.value:
        return True

    props_map = {p.field_name: p.value for p in participant_props}
    experiment_converter = ExperimentStorageConverter(experiment)
    field_map = experiment_converter.get_field_type_map()
    return passes_filters(props_map, field_map, experiment_converter.get_design_spec_filters())


def get_or_create_assignment_for_participant(
    xngin_session: Session,
    experiment: tables.Experiment,
    participant_id: str,
    create_if_none: bool,
    properties: list[ParticipantProperty] | None,
    random_state: int | None = None,
) -> GetParticipantAssignmentResponse:
    """Get or create the arm assignment for a specific participant in a non-CMAB experiment.

    Concurrent calls for the same participant return the same assignment.

    If properties are provided for a FREQ_ONLINE experiment, they are used to filter the participant
    to determine eligibility.  Assignment is None if it does not pass the filters.

    Set create_if_none=False to only get an assignment if it already exists; do not create a new one.
    """

    assignment = get_existing_assignment_for_participant(
        xngin_session=xngin_session,
        experiment_id=experiment.id,
        participant_id=participant_id,
        experiment_type=experiment.experiment_type,
    )

    if not assignment and create_if_none and experiment.stopped_assignments_at is None:
        if experiment.experiment_type == ExperimentsType.CMAB_ONLINE.value:
            raise LateValidationError(
                f"New arm assignments for {ExperimentsType.CMAB_ONLINE.value} cannot be created at this endpoint, "
                f"please use the corresponding POST endpoint instead."
            )

        if not properties or _participant_passes_filters(experiment, properties):
            assignment = create_assignment_for_participant(
                xngin_session=xngin_session,
                experiment=experiment,
                participant_id=participant_id,
                random_state=random_state,
            )

    return GetParticipantAssignmentResponse(
        experiment_id=experiment.id,
        participant_id=participant_id,
        assignment=assignment,
    )


def choose_online_arm(
    experiment: tables.Experiment,
    random_state: int | None = None,
) -> tables.Arm:
    """Choose an arm for online experiments using simple or weighted random assignment depending on its design."""
    # Sort by arm name to ensure deterministic assignment with seed for tests.
    sorted_arms = sorted(experiment.arms, key=lambda a: a.name)
    arm_weights_as_probabilities = None

    arm_id_to_weight = {arm.id: arm.arm_weight for arm in experiment.arms if arm.arm_weight is not None}
    if len(arm_id_to_weight) == len(experiment.arms):
        # Convert to probabilities for weighted random selection.
        arm_weights_sorted = [arm_id_to_weight[arm.id] for arm in sorted_arms]
        sum_weights = sum(arm_weights_sorted)
        arm_weights_as_probabilities = [w / sum_weights for w in arm_weights_sorted]

    rng = np.random.default_rng(random_state)
    index = rng.choice(len(sorted_arms), p=arm_weights_as_probabilities)
    return sorted_arms[index]


def create_assignment_for_participant(
    xngin_session: Session,
    experiment: tables.Experiment,
    participant_id: str,
    sorted_context_vals: list[float] | None = None,
    random_state: int | None = None,
) -> Assignment | None:
    """Creates an assignment for a participant, or returns their existing one. Returned value excludes strata.

    Assignments are immutable. If the participant already has one, including one that a concurrent request created
    after the caller checked, that assignment is returned and ArmStats is not incremented.

    sorted_context_vals are assumed to be sorted by the experiment's corresponding context ids in ascending order.

    Returns None when the experiment is not accepting new assignments: assignments are stopped, the experiment is
    preassigned, or its end date has passed. If the end date has passed, records that it stopped assigning, with reason
    END_DATE. Extending the end date clears that stop; see admin_api.update_experiment.

    Raises ExperimentsAssignmentError if the experiment is not committed, has no arms, or the CMAB context values are
    missing or the wrong length.
    """
    if experiment.stopped_assignments_at is not None:
        # Experiment is stopped, so no new assignments can be made.
        return None

    if experiment.state != ExperimentState.COMMITTED:
        raise ExperimentsAssignmentError(f"Invalid experiment state: {experiment.state}")

    if len(experiment.arms) == 0:
        raise ExperimentsAssignmentError("Experiment has no arms")

    # Don't allow new assignments for experiments that have ended.
    now = datetime.now(UTC)
    if experiment.end_date < now:
        # The WHERE clause checks the end date again in the database, so a request that loaded the experiment just
        # before its end date was extended does not record a stop that the extension has made obsolete.
        xngin_session.execute(
            update(tables.Experiment)
            .where(
                tables.Experiment.id == experiment.id,
                tables.Experiment.end_date < now,
                tables.Experiment.stopped_assignments_at.is_(None),
            )
            .values(stopped_assignments_at=now, stopped_assignments_reason=StopAssignmentReason.END_DATE)
            .execution_options(synchronize_session="fetch")
        )
        xngin_session.commit()
        return None

    try:
        # Create and save the new assignment. The pg_insert() API allows us to read the
        # database-generated created_at value without needing to refresh the object in the
        # SQLAlchemy cache. Idempotency is implemented using ON CONFLICT DO NOTHING, making the insert return None when
        # the participant already has an assignment, and we return the existing assignment instead.
        experiment_type = ExperimentsType(experiment.experiment_type)
        match experiment_type:
            case ExperimentsType.FREQ_PREASSIGNED:
                # Preassigned experiments are not allowed to have new assignments added.
                return None
            case ExperimentsType.FREQ_ONLINE:
                # For online frequentist, create a new assignment
                # with simple random assignment or weighted random assignment if arm_weights are specified.
                chosen_arm = choose_online_arm(experiment=experiment, random_state=random_state)
                result = (
                    xngin_session.execute(
                        pg_insert(tables.ArmAssignment)
                        .values(
                            experiment_id=experiment.id,
                            participant_id=participant_id,
                            arm_id=chosen_arm.id,
                            strata=[],
                        )
                        .on_conflict_do_nothing(
                            index_elements=[tables.ArmAssignment.experiment_id, tables.ArmAssignment.participant_id]
                        )
                        .returning(tables.ArmAssignment.created_at)
                    )
                ).fetchone()
            case ExperimentsType.MAB_ONLINE | ExperimentsType.MAB_ONLINE_DWH | ExperimentsType.CMAB_ONLINE:
                if experiment_type == ExperimentsType.CMAB_ONLINE:
                    if not sorted_context_vals:
                        raise ExperimentsAssignmentError(
                            "Context values are required for contextual multi-armed bandit experiments"
                        )
                    if len(sorted_context_vals) != len(experiment.contexts):
                        raise ExperimentsAssignmentError(
                            f"Expected {len(experiment.contexts)} context values, got {len(sorted_context_vals)}"
                        )

                chosen_arm = choose_bandit_arm(
                    experiment=experiment,
                    sorted_context_vals=sorted_context_vals,
                    random_state=random_state,
                )
                result = (
                    xngin_session.execute(
                        pg_insert(tables.Draw)
                        .values(
                            experiment_id=experiment.id,
                            participant_id=participant_id,
                            arm_id=chosen_arm.id,
                            context_vals=sorted_context_vals,
                            current_alpha=chosen_arm.alpha,
                            current_beta=chosen_arm.beta,
                            current_mu=chosen_arm.mu,
                            current_covariance=chosen_arm.covariance,
                        )
                        .on_conflict_do_nothing(index_elements=[tables.Draw.experiment_id, tables.Draw.participant_id])
                        .returning(tables.Draw.created_at)
                    )
                ).fetchone()
            case _:
                raise ExperimentsAssignmentError(f"Invalid experiment type: {experiment_type}")

        if result is None:
            # The participant already has an assignment, usually because a concurrent request created it after the
            # caller checked. Assignments are immutable, so return the existing one.
            return get_existing_assignment_for_participant(
                xngin_session=xngin_session,
                experiment_id=experiment.id,
                participant_id=participant_id,
                experiment_type=experiment_type,
            )
        created_at = result[0]
        stmt = (
            pg_insert(tables.ArmStats)
            .values(arm_id=chosen_arm.id, population=1)
            .on_conflict_do_update(
                index_elements=[tables.ArmStats.arm_id],
                set_={
                    "population": tables.ArmStats.population + 1,
                },
            )
        )
        xngin_session.execute(stmt)
        xngin_session.commit()
    except IntegrityError as e:
        xngin_session.rollback()
        raise ExperimentsAssignmentError(f"Failed to assign participant '{participant_id}'") from e

    return Assignment(
        participant_id=participant_id,
        cluster_key=None,
        arm_id=chosen_arm.id,
        arm_name=chosen_arm.name,
        created_at=created_at,
        strata=[],
        context_values=sorted_context_vals,
    )


def make_sample_calls(experiment: tables.Experiment) -> SampleCalls | None:
    """Build example API calls for an experiment, for the admin UI's integration guide.

    The backend fills in everything it knows (the experiment id in the path, a real example arm, a
    type-correct example outcome); participant_id and API key stay as placeholders. Returns None for
    experiment types that have no meaningful example yet (currently CMAB, whose assignment needs a
    context vector).

    MAB_ONLINE_DWH gets no outcome example because the outcome API rejects that type.

    Requires experiment.arms to be loaded (experiment.experiment_filters for FREQ_ONLINE
    experiments).
    """
    experiment_type = ExperimentsType(experiment.experiment_type)
    if experiment_type.is_cmab():
        return None

    base_path = f"{constants.API_PREFIX_V1}/experiments/{experiment.id}/assignments/{{participant_id}}"
    api_key_header = {"X-API-Key": "<your-api-key>"}
    is_bandit = experiment_type.is_bandit()

    # A participant is assigned exactly one arm, so show a real one to make the example concrete.
    # arms are ordered baseline-first, so arms[0] (the control) is the natural illustrative value;
    # fall back to placeholders if arms aren't loaded.
    example_arm = experiment.arms[0] if experiment.arms else None
    arm_id_example = example_arm.id if example_arm else "<arm_id>"
    arm_name_example = example_arm.name if example_arm else "<arm_name>"

    # A filtered freq_online experiment must assign via assign_with_filters: the plain GET can't
    # evaluate filters, so it would assign everyone. Its GET example is therefore read-only
    # (create_if_none=false). (Filterless freq_online assigns fine via GET.)
    is_filtered = experiment_type == ExperimentsType.FREQ_ONLINE and bool(experiment.experiment_filters)

    get_assignment_response = GetParticipantAssignmentResponse(
        experiment_id=experiment.id,
        participant_id="{participant_id}",
        assignment=Assignment(
            arm_id=arm_id_example,
            participant_id="{participant_id}",
            arm_name=arm_name_example,
        ),
    )
    calls = [
        SampleCall(
            label="Get existing assignment" if is_filtered else "Get assignment",
            method="GET",
            path=f"{base_path}?create_if_none=false" if is_filtered else base_path,
            headers=api_key_header,
            example_response=get_assignment_response.model_dump(mode="json"),
        ),
    ]

    if is_bandit and experiment.reward_type is not None and experiment_type != ExperimentsType.MAB_ONLINE_DWH:
        # Pick a type-correct example outcome: 0/1 for a Bernoulli reward, otherwise an illustrative
        # number.
        outcome_example: float = 1.5
        if LikelihoodTypes(experiment.reward_type) == LikelihoodTypes.BERNOULLI:
            outcome_example = 1
        outcome_request = UpdateBanditArmOutcomeRequest(outcome=outcome_example)
        outcome_response = ArmBandit(arm_id=arm_id_example, arm_name=arm_name_example)
        calls.append(
            SampleCall(
                label="Report outcome",
                method="POST",
                path=f"{base_path}/outcome",
                headers=api_key_header,
                body=outcome_request.model_dump(mode="json"),
                example_response=outcome_response.model_dump(mode="json"),
            ),
        )

    if is_filtered:
        # One example property per filter; value is a per-participant placeholder. Listed first
        # because this is the assigning call filtered integrators are expected to use.
        filters_request = OnlineAssignmentWithFiltersRequest(
            properties=[
                ParticipantProperty(field_name=ef.field_name, value="<value>") for ef in experiment.experiment_filters
            ]
        )
        calls.insert(
            0,
            SampleCall(
                label="Get assignment (with filters)",
                method="POST",
                path=f"{base_path}/assign_with_filters",
                headers=api_key_header,
                body=filters_request.model_dump(mode="json"),
                example_response=get_assignment_response.model_dump(mode="json"),
            ),
        )

    return SampleCalls(calls=calls)


def _check_outcome_against_mab_dwh_target(
    experiment_fields: list[tables.ExperimentField],
    outcome: float,
) -> None:
    """Reject outcomes that don't match the stored target column's data_type storage class."""
    target_field = next(ef for ef in experiment_fields if ef.is_target)
    target_type = DataType(target_field.data_type)
    if target_type.storage_class() == DataTypeStorageClass.BOOLEAN and outcome not in {0, 1}:
        raise LateValidationError(
            f"Invalid outcome {outcome} for target field '{target_field.field_name}' "
            f"of type {target_type.value}: must be 0 or 1 for boolean targets."
        )


def _arm_has_applied_outcomes(xngin_session: Session, experiment_id: str, arm_id: str) -> bool:
    """Whether an earlier arm update has already folded some of the arm's outcomes into its parameters."""
    return xngin_session.execute(
        select(
            select(tables.Draw.participant_id)
            .where(
                tables.Draw.experiment_id == experiment_id,
                tables.Draw.arm_id == arm_id,
                tables.Draw.outcome.is_not(None),
                tables.Draw.applied_at.is_not(None),
            )
            .exists()
        )
    ).scalar_one()


def _claim_outcomes_for_arm(
    xngin_session: Session,
    experiment_id: str,
    arm_id: str,
    experiment_type: ExperimentsType,
    from_initial_prior: bool = False,
) -> tuple[list[float], list[list[float]] | None]:
    """Mark the arm's outcomes as applied, and return them.

    By default only the not-yet-applied outcomes (applied_at IS NULL) are claimed. With from_initial_prior, every
    recorded outcome is claimed (and re-marked), since a rebuild from the prior needs all of them.

    Marking and reading happen in one UPDATE ... RETURNING statement, so the rows marked are exactly the rows
    returned. The statement only sees outcomes that are committed before this update is executed. Any outcome that
    committed while or after this update is executed, stays unapplied and will be picked up by the next update.
    In this way, each outcome is used exactly once in an arm update.

    Returns the outcomes in no particular order, since the batch update doesn't depend on order. Context values are
    returned alongside, one per outcome, only for contextual bandits. Returns an empty list if there are none.
    """
    stmt = update(tables.Draw).where(
        tables.Draw.experiment_id == experiment_id,
        tables.Draw.arm_id == arm_id,
        tables.Draw.outcome.is_not(None),
    )
    if not from_initial_prior:
        stmt = stmt.where(tables.Draw.applied_at.is_(None))
    stmt = stmt.values(applied_at=datetime.now(UTC)).returning(tables.Draw.outcome, tables.Draw.context_vals)
    rows = xngin_session.execute(stmt).all()
    outcomes = [row.outcome for row in rows]
    if experiment_type == ExperimentsType.CMAB_ONLINE:
        return outcomes, [row.context_vals for row in rows]
    return outcomes, None


def record_bandit_outcome_impl(
    xngin_session: Session,
    experiment: tables.Experiment,
    participant_id: str,
    outcome: float,
    autofailed_outcome: bool = False,
) -> tuple[str, list[float] | None]:
    """Validate and store a participant's outcome on their draw, without updating the arm.

    Returns the draw's arm ID and context values (None for non-contextual bandits). Does not complete the
    caller's transaction.
    """
    # Not supported for frequentist experiments
    design_spec = ExperimentStorageConverter(experiment).get_design_spec()

    match design_spec:
        case MABExperimentSpec() | MABDwhExperimentSpec() | CMABExperimentSpec():
            pass
        case PreassignedFrequentistExperimentSpec() | OnlineFrequentistExperimentSpec():
            raise LateValidationError("Cannot dynamically update arms for frequentist experiments.")
        case _:
            assert_never(design_spec)

    # Look up the participant's assignment if it exists
    assignment = get_existing_assignment_for_participant(
        xngin_session, experiment.id, participant_id, experiment.experiment_type
    )
    if not assignment:
        raise ExperimentsAssignmentError(
            f"Participant {participant_id} does not have an assignment for which to record an outcome.",
        )
    if assignment.outcome is not None:
        raise ExperimentsAssignmentError(
            f"Participant {participant_id} already has an outcome recorded.",
        )

    if design_spec.reward_type == LikelihoodTypes.BERNOULLI and outcome not in {
        0,
        1,
    }:
        raise LateValidationError(f"Invalid outcome for binary reward type: {outcome}. Must be 0 or 1.")

    # For DWH-backed bandits, type-check the outcome against the stored target column's data_type.
    if isinstance(design_spec, MABDwhExperimentSpec):
        _check_outcome_against_mab_dwh_target(experiment.experiment_fields, outcome)

    result = xngin_session.execute(
        update(tables.Draw)
        .where(
            tables.Draw.participant_id == participant_id,
            tables.Draw.experiment_id == experiment.id,
            tables.Draw.outcome.is_(None),  # guard against double-write at DB level
        )
        .values(observed_at=datetime.now(UTC), outcome=outcome, autofailed_outcome=autofailed_outcome)
        .returning(tables.Draw.arm_id, tables.Draw.context_vals)
    )
    row = result.one_or_none()
    if row is None:
        raise ExperimentsAssignmentError(
            f"Participant '{participant_id}' already has a recorded outcome for this experiment.",
        )
    return row.arm_id, row.context_vals


def update_bandit_arm_outcome_stats_impl(
    xngin_session: Session, arm_id: str, outcome: float, context_vals: list[float] | None
) -> None:
    """Add one outcome to the arm's running sums in BanditArmOutcomeStats.

    Non-contextual bandits (context_vals is None) are treated as having a single constant context of 1.
    """
    stats = tables.BanditArmOutcomeStats
    context = np.array([1.0] if context_vals is None else context_vals, dtype=float)
    outcome_squared = outcome**2
    context_outcome = (context * outcome).tolist()
    context_outer_product = np.outer(context, context).tolist()
    stmt = (
        pg_insert(stats)
        .values(
            arm_id=arm_id,
            population=1,
            outcome_squared=outcome_squared,
            context_outcome=context_outcome,
            context_outer_product=context_outer_product,
        )
        .on_conflict_do_update(
            index_elements=[stats.arm_id],
            set_={
                "population": stats.population + 1,
                "outcome_squared": stats.outcome_squared + outcome_squared,
                # `+` on whole Postgres arrays concatenates them, so add element by element (indexes start at 1).
                "context_outcome": pg_array([
                    stats.context_outcome[i] + value for i, value in enumerate(context_outcome, start=1)
                ]),
                "context_outer_product": pg_array([
                    pg_array([stats.context_outer_product[i][j] + value for j, value in enumerate(row, start=1)])
                    for i, row in enumerate(context_outer_product, start=1)
                ]),
            },
        )
    )
    xngin_session.execute(stmt)


def _read_outcome_sums(xngin_session: Session, arm_id: str) -> OutcomeSums:
    """Read the arm's BanditArmOutcomeStats. Raises NoResultFound if none of its outcomes were added to them."""
    stats = tables.BanditArmOutcomeStats
    row = xngin_session.execute(
        select(stats.population, stats.outcome_squared, stats.context_outcome, stats.context_outer_product).where(
            stats.arm_id == arm_id
        )
    ).one()
    return OutcomeSums(
        num_outcomes=row.population,
        outcome_squared=row.outcome_squared,
        context_outcome=np.array(row.context_outcome),
        context_outer_product=np.array(row.context_outer_product),
    )


def update_bandit_arms_impl(
    xngin_session: Session, experiment: tables.Experiment, update_from_initial_prior: bool = False
) -> int:
    """Update every arm's parameters with the outcomes recorded since the arm was last updated.

    With update_from_initial_prior=True, every arm is instead rebuilt from its initial prior using all of its recorded
    outcomes, applied or not. Use it to repair arms, or to undo the drift of incremental Laplace updates.

    Each update starts from the arm's current parameters and applies only the outcomes not yet applied (draws whose
    applied_at is NULL), then marks them applied. The marks and the new parameters commit together in the caller's
    transaction, so a retried or interrupted run never counts an outcome twice, and running it again with nothing new
    leaves the arms unchanged. For Beta arms this gives exactly the same parameters as fitting all outcomes at once from
    the prior. For Normal-prior/Bernoulli arms (Laplace approximation) it is the standard online approximation and can
    drift slightly from a full refit.

    For Normal-prior/Normal-likelihood arms, each update first re-estimates the likelihood's standard deviation from the
    running sums over all of the arm's outcomes (BanditArmOutcomeStats), whatever update_from_initial_prior is. That
    estimate weights the outcomes applied by this update; earlier outcomes keep the weight they were applied with until
    a rebuild with update_from_initial_prior=True.

    An arm none of whose outcomes have been applied yet starts from its initial prior instead. That covers new
    experiments, and also experiments whose arms were updated before applied_at existed: their stored parameters are
    rebuilt from the prior and all outcomes on the first run.

    The arms are updated in place, so experiment.arms holds the new parameters afterwards. Draws keep their current_*
    columns, the parameters the participant was assigned under. Returns the number of outcomes applied by this call,
    across all arms. Does not complete the caller's transaction.
    """
    experiment_type = ExperimentsType(experiment.experiment_type)
    is_normal_normal = (
        experiment.prior_type == PriorTypes.NORMAL.value and experiment.reward_type == LikelihoodTypes.NORMAL.value
    )
    # Lock the arms in a fixed order so concurrent recomputes of the same experiment (worker and any manual trigger)
    # queue behind each other instead of deadlocking or interleaving their writes.
    arms = xngin_session.scalars(
        select(tables.Arm)
        .where(tables.Arm.experiment_id == experiment.id)
        .order_by(tables.Arm.id)
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    ).all()

    num_outcomes = 0
    for arm in arms:
        # Start from the prior when the caller asks for a rebuild, or when nothing has been applied to this arm yet:
        # then its stored parameters may not reflect its outcomes (e.g. updated by older code). Check before
        # claiming, since claiming marks outcomes applied.
        from_initial_prior = update_from_initial_prior or not _arm_has_applied_outcomes(
            xngin_session, experiment.id, arm.id
        )
        outcomes, context_vals = _claim_outcomes_for_arm(
            xngin_session,
            experiment_id=experiment.id,
            arm_id=arm.id,
            experiment_type=experiment_type,
            from_initial_prior=from_initial_prior,
        )
        if not outcomes:
            continue
        num_outcomes += len(outcomes)
        llhood_sd = DEFAULT_LLHOOD_SD
        if is_normal_normal:
            outcome_sums = _read_outcome_sums(xngin_session, arm.id)
            mu_init = np.full(len(outcome_sums.context_outcome), arm.mu_init)
            llhood_sd = estimate_llhood_sd(mu_init, outcome_sums)
        updated_parameters = update_bandit_arm(
            experiment=experiment,
            arm_to_update=arm,
            outcomes=outcomes,
            contexts=context_vals,
            llhood_sd=llhood_sd,
            from_initial_prior=from_initial_prior,
        )

        match updated_parameters:
            case UpdateTypeBeta():
                arm.alpha = updated_parameters.alpha
                arm.beta = updated_parameters.beta
            case UpdateTypeNormal():
                arm.mu = updated_parameters.mu
                arm.covariance = updated_parameters.covariance

    return num_outcomes


def convert_assignment_results_to_assign_summary(
    arms: Sequence[tables.Arm],
    assignment_result: AssignmentResult,
    balance_check: BalanceCheck | None,
) -> AssignSummary:
    """Build an AssignSummary directly from in-memory assignment results."""
    counts = np.bincount(assignment_result.treatment_ids, minlength=len(arms))
    arm_sizes = [
        ArmSize(
            arm=Arm(arm_id=arm.id, arm_name=arm.name),
            size=int(counts[i]),
            cluster_count=(
                None if assignment_result.arm_cluster_pop is None else int(assignment_result.arm_cluster_pop[i])
            ),
        )
        for i, arm in enumerate(arms)
    ]
    return AssignSummary(
        balance_check=balance_check,
        arm_sizes=arm_sizes,
        sample_size=len(assignment_result.treatment_ids),
    )


def get_assign_summary(
    arms: Sequence[tables.Arm],
    *,
    experiment_type: ExperimentsType,
    balance_check: BalanceCheck | None,
    include_cluster_counts: bool = False,
) -> AssignSummary:
    """Constructs an AssignSummary from the experiment's arms and their arm_stats counters.

    Callers must preload Arm.stats. An arm without an arm_stats row has no assignments yet.
    Reads the stats as loaded; reload the arms if this session has since assigned or deleted data.
    """
    arm_sizes = [
        ArmSize(
            arm=Arm(arm_id=arm.id, arm_name=arm.name),
            size=0 if arm.stats is None else arm.stats.population,
            cluster_count=arm.stats.cluster_count if include_cluster_counts and arm.stats is not None else None,
        )
        for arm in arms
    ]

    if experiment_type in {ExperimentsType.MAB_ONLINE, ExperimentsType.MAB_ONLINE_DWH, ExperimentsType.CMAB_ONLINE}:
        balance_check = None

    return AssignSummary(
        balance_check=balance_check,
        arm_sizes=arm_sizes,
        sample_size=sum(arm_size.size for arm_size in arm_sizes),
    )


def analyze_experiment_freq_impl(
    xngin_session: Session,
    dsconfig: DatasourceConfig,
    experiment: tables.Experiment,
    baseline_arm_id: str,
    metrics: list[DesignSpecMetricRequest],
    *,
    dwh_timeout: float | None = None,
) -> FreqExperimentAnalysisResponse:
    """Analyze a frequentist experiment. Assumes arms and arm_assignments are preloaded."""

    unique_id_field = experiment.unique_id_field()
    if experiment.datasource_table is None or unique_id_field is None:
        raise StatsAnalysisError("Experiment must have a datasource table and unique ID field to analyze.")

    include_cluster = experiment.cluster_key_field() is not None
    participant_ids, assignments_df = read_assignments_efficiently(
        xngin_session, experiment.id, include_cluster_key=include_cluster
    )
    if assignments_df.empty:
        raise StatsNoParticipantsError()

    metric_names = [metric.field_name for metric in metrics]
    with DwhSession.open(dsconfig.dwh, timeout=dwh_timeout) as dwh:
        # Mark the start of the analysis as when we begin pulling outcomes.
        created_at = datetime.now(UTC)
        participant_outcomes = dwh.get_participant_metrics(
            experiment.datasource_table,
            metric_names=metric_names,
            unique_id_field=unique_id_field.field_name,
            participant_ids=participant_ids,
        )

    if len(participant_outcomes) == 0:
        raise StatsAnalysisError(
            "No assigned participants found in the datasource. Check that "
            f"ids used in assignment are usable with your unique identifier ({unique_id_field.field_name}), and "
            "that metric data exists for them."
        )

    # We want to notify the user if there are participants assigned to the experiment that are not
    # in the data warehouse. E.g. in an online experiment, perhaps a new user was assigned
    # before their info was synced to the dwh.
    num_participants = len(participant_ids)
    num_missing_participants = num_participants - len(participant_outcomes)

    analyze_results = analyze_freq_experiment(
        assignments_df,
        participant_outcomes,
        metric_names,
        unit_col=tables.ArmAssignment.participant_id.name,
        arm_col=tables.ArmAssignment.arm_id.name,
        cluster_col=tables.ArmAssignment.cluster_key.name if include_cluster else None,
        baseline_arm_id=baseline_arm_id,
        alpha=experiment.alpha,
    )

    metric_analyses = []
    for metric in metrics:
        metric_name = metric.field_name
        arm_analyses = []
        for arm in experiment.arms:
            if arm.id in analyze_results[metric_name]:
                arm_result = analyze_results[metric_name][arm.id]
                arm_analyses.append(
                    ArmAnalysis(
                        arm_id=arm.id,
                        arm_name=arm.name,
                        arm_description=arm.description,
                        is_baseline=arm_result.is_baseline,
                        estimate=arm_result.estimate,
                        p_value=arm_result.p_value,
                        t_stat=arm_result.t_stat,
                        std_error=arm_result.std_error,
                        ci_lower=arm_result.ci_lower,
                        ci_upper=arm_result.ci_upper,
                        mean=arm_result.mean,
                        mean_ci_lower=arm_result.mean_ci_lower,
                        mean_ci_upper=arm_result.mean_ci_upper,
                        num_missing_values=arm_result.num_missing_values,
                    )
                )
            else:
                # If arm.id is missing due to no participants or partcipants with outcomes yet, append a default
                arm_analyses.append(
                    ArmAnalysis(
                        arm_id=arm.id,
                        arm_name=arm.name,
                        arm_description=arm.description,
                        is_baseline=arm.id == baseline_arm_id,
                        estimate=float("nan"),
                        p_value=float("nan"),
                        t_stat=float("nan"),
                        std_error=float("nan"),
                        ci_lower=float("nan"),
                        ci_upper=float("nan"),
                        mean=float("nan"),
                        mean_ci_lower=float("nan"),
                        mean_ci_upper=float("nan"),
                        num_missing_values=-1,  # -1 indicates arm analysis not available
                    )
                )
        metric_analyses.append(MetricAnalysis(metric_name=metric_name, metric=metric, arm_analyses=arm_analyses))

    return FreqExperimentAnalysisResponse(
        experiment_id=experiment.id,
        metric_analyses=metric_analyses,
        num_participants=num_participants,
        num_missing_participants=num_missing_participants,
        created_at=created_at,
    )


def read_assignments_efficiently(
    xngin_session: Session,
    experiment_id: str,
    *,
    include_cluster_key: bool = False,
) -> tuple[list[str], DataFrame]:
    """Reads an experiment's assignments by streaming rows directly from Postgres.

    Participant IDs and cluster keys are opaque strings and are returned exactly as stored. A NULL cluster_key is
    returned as None.
    """
    column_names = [
        tables.ArmAssignment.arm_id.name,
        tables.ArmAssignment.participant_id.name,
    ]
    if include_cluster_key:
        column_names.append(tables.ArmAssignment.cluster_key.name)

    joined_column_names = sql.SQL(", ").join(sql.Identifier(name) for name in column_names)
    select_query = t"SELECT {joined_column_names:q} FROM arm_assignments WHERE experiment_id = {experiment_id}"
    arm_ids: list[str] = []
    participant_ids: list[str] = []
    cluster_keys: list[str | None] = []
    for row in stream(xngin_session, select_query, ASSIGNMENT_STREAM_FETCH_SIZE_ROWS):
        arm_ids.append(sys.intern(row[0]))  # reduce memory by only storing one instance of each arm_id
        participant_ids.append(row[1])
        if include_cluster_key:
            cluster_keys.append(row[2])

    data: dict[str, list[str] | list[str | None]] = {
        tables.ArmAssignment.arm_id.name: arm_ids,
        tables.ArmAssignment.participant_id.name: participant_ids,
    }
    if include_cluster_key:
        data[tables.ArmAssignment.cluster_key.name] = cluster_keys
    return participant_ids, pd.DataFrame(data, dtype=object, copy=False)


@dataclass(frozen=True, slots=True)
class DrawsOutcomeAggregates:
    """Aggregate statistics over the non-null outcomes of an experiment's draws."""

    n_outcomes: int
    fraction_autofailed_outcomes: float


def analyze_experiment_bandit_impl(
    xngin_session: Session,
    experiment: tables.Experiment,
    context_vals: list[float] | None = None,
) -> BanditExperimentAnalysisResponse:
    """Analyze a bandit experiment. Assumes arms are preloaded."""
    aggregates = _draws_outcome_aggregates(xngin_session, experiment.id)

    per_arm_llhood_sd_estimate: dict[str, float] | None = None
    if experiment.reward_type == LikelihoodTypes.NORMAL.value and experiment.prior_type == PriorTypes.NORMAL.value:
        per_arm_llhood_sd_estimate = {}
        for arm in experiment.arms:
            try:
                arm_sums = _read_outcome_sums(xngin_session, arm.id)
            except NoResultFound:
                per_arm_llhood_sd_estimate[arm.id] = DEFAULT_LLHOOD_SD
                continue
            mu_init = np.full(len(arm_sums.context_outcome), arm.mu_init)
            per_arm_llhood_sd_estimate[arm.id] = estimate_llhood_sd(mu_init, arm_sums)

    arm_analyses = analyze_bandit_experiment(
        experiment=experiment,
        context_vals=context_vals,
        per_arm_llhood_sd_estimate=per_arm_llhood_sd_estimate,
    )
    return BanditExperimentAnalysisResponse(
        experiment_id=experiment.id,
        arm_analyses=arm_analyses,
        n_outcomes=aggregates.n_outcomes,
        fraction_automatically_failed=aggregates.fraction_autofailed_outcomes,
        created_at=datetime.now(UTC),
        contexts=context_vals,
    )


def _draws_outcome_aggregates(xngin_session: Session, experiment_id: str) -> DrawsOutcomeAggregates:
    """Count of non-null outcomes."""
    n_outcomes = xngin_session.execute(
        select(func.count(tables.Draw.outcome)).where(
            tables.Draw.experiment_id == experiment_id,
            tables.Draw.outcome.is_not(None),
        )
    ).scalar_one()
    fraction_autofailed_outcomes = xngin_session.execute(
        select(func.coalesce(func.avg(tables.Draw.autofailed_outcome.cast(Integer)), 0.0)).where(
            tables.Draw.experiment_id == experiment_id,
            tables.Draw.outcome.is_not(None),
        )
    ).scalar_one()
    return DrawsOutcomeAggregates(
        n_outcomes=n_outcomes,
        fraction_autofailed_outcomes=fraction_autofailed_outcomes,
    )
