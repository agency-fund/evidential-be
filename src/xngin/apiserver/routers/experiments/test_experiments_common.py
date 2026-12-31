import csv
from collections import defaultdict
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextlib import nullcontext as does_not_raise
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import StringIO
from typing import cast

import numpy as np
import pytest
from deepdiff import DeepDiff
from pydantic import HttpUrl, TypeAdapter
from sqlalchemy import Boolean, Column, MetaData, String, Table, event, insert, select, update
from sqlalchemy.orm import Session

from xngin.apiserver import database
from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.exceptions_common import LateValidationError
from xngin.apiserver.routers.admin import admin_api
from xngin.apiserver.routers.admin.admin_api_types import UpdateExperimentRequest
from xngin.apiserver.routers.common_api_types import (
    Arm,
    ArmBandit,
    CMABExperimentSpec,
    Context,
    ContextType,
    CreateExperimentRequest,
    DesignSpec,
    DesignSpecMetric,
    DesignSpecMetricRequest,
    ExperimentsType,
    Filter,
    GetExperimentResponse,
    LikelihoodTypes,
    ListExperimentsResponse,
    MABDwhExperimentSpec,
    MABExperimentSpec,
    MetricPowerAnalysis,
    MetricType,
    OnlineFrequentistExperimentSpec,
    ParticipantProperty,
    PowerResponse,
    PreassignedFrequentistExperimentSpec,
    PriorTypes,
    Stratum,
)
from xngin.apiserver.routers.common_enums import (
    DataType,
    ExperimentState,
    Relation,
    StopAssignmentReason,
    UpdateTypeBeta,
    UpdateTypeNormal,
)
from xngin.apiserver.routers.experiments import experiments_common
from xngin.apiserver.routers.experiments.experiments_common import (
    ExperimentsAssignmentError,
    analyze_experiment_bandit_impl,
    analyze_experiment_freq_impl,
    commit_experiment_impl,
    convert_assignment_results_to_assign_summary,
    create_assignment_for_participant,
    create_bandit_online_experiment_impl,
    create_experiment_impl,
    create_freq_online_experiment_impl,
    create_preassigned_experiment_impl,
    fetch_fields_or_raise,
    fetch_mab_dwh_fields_or_raise,
    get_assign_summary,
    get_existing_assignment_for_participant,
    get_experiment_impl,
    get_or_create_assignment_for_participant,
    make_sample_calls,
    make_schema_from_experiment,
    record_bandit_outcome_impl,
    update_bandit_arm_outcome_stats_impl,
    update_bandit_arms_impl,
)
from xngin.apiserver.routers.experiments.experiments_common_csv import (
    get_experiment_assignments_as_csv_impl,
    get_experiment_assignments_impl,
)
from xngin.apiserver.routers.experiments.property_filters import passes_filters
from xngin.apiserver.routers.preloads import (
    EXPERIMENT_FIELDS_WITH_FILTERS,
    EXPERIMENT_JOINED_ARMS_WITH_STATS,
    EXPERIMENT_WEBHOOKS_AND_CONTEXTS,
    build_preload_options,
)
from xngin.apiserver.sqla import tables
from xngin.apiserver.storage.storage_format_converters import ExperimentStorageConverter
from xngin.apiserver.testing.assertions import assert_dates_equal
from xngin.apiserver.testing.helpers import RowProtocolMixin
from xngin.apiserver.testing.testing_dwh_def import TESTING_DWH_TABLE_NAME
from xngin.stats.assignment import AssignmentResult
from xngin.stats.bandit_sampling import DEFAULT_LLHOOD_SD, OutcomeSums, estimate_llhood_sd, update_arm


def make_createexperimentrequest_json(
    experiment_type: str = "freq_preassigned",
    *,
    prior_type: PriorTypes = PriorTypes.NORMAL,
    reward_type: LikelihoodTypes = LikelihoodTypes.NORMAL,
    num_arms: int = 2,
    table_name: str | None = None,
    primary_key: str | None = None,
    desired_n: int | None = None,
    target_field_name: str = "is_onboarded",
    enable_autofail: bool = False,
    autofail_window: int = 24,
    autofail_outcome_value: float = 0.0,
):
    """Make a basic CreateExperimentRequest JSON object.

    This does not add any power analyses or balance checks, nor do any validation.

    The autofail arguments only apply to the bandit experiment types; frequentist specs have no
    such fields.
    """
    experiment_type = ExperimentsType(experiment_type)
    autofail_spec = (
        {
            "enable_autofail": enable_autofail,
            "autofail_window": autofail_window,
            "autofail_outcome_value": autofail_outcome_value,
        }
        if enable_autofail
        else {}
    )
    match experiment_type:
        case ExperimentsType.FREQ_PREASSIGNED | ExperimentsType.FREQ_ONLINE:
            table_name = table_name or TESTING_DWH_TABLE_NAME
            primary_key = primary_key or "id"
            return {
                "design_spec": {
                    "table_name": table_name,
                    "primary_key": primary_key,
                    "experiment_name": "test",
                    "description": "test",
                    "experiment_type": experiment_type,
                    # Attach UTC tz, but use dates_equal() to compare to respect db storage support
                    "start_date": "2024-01-01T00:00:00+00:00",
                    # default our experiment to end in the future
                    "end_date": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
                    "arms": [
                        {
                            "arm_name": "control",
                            "arm_description": "control",
                        },
                        {
                            "arm_name": "treatment",
                            "arm_description": "treatment",
                        },
                    ],
                    "filters": [],
                    "strata": [{"field_name": "gender"}],
                    "metrics": [
                        {
                            "field_name": "is_onboarded",
                            "metric_pct_change": 0.1,
                        }
                    ],
                    "power": 0.8,
                    "alpha": 0.05,
                    "fstat_thresh": 0.2,
                    "desired_n": desired_n,
                },
            }
        case ExperimentsType.MAB_ONLINE:
            arm_spec = {
                "arm_name": "string",
                "arm_description": "string",
                "alpha_init": 50.0 if prior_type == PriorTypes.BETA else None,
                "beta_init": 1.0 if prior_type == PriorTypes.BETA else None,
                "mu_init": 10.0 if prior_type == PriorTypes.NORMAL else None,
                "sigma_init": 1.0 if prior_type == PriorTypes.NORMAL else None,
            }
            arm_spec_2 = {
                "arm_name": "string",
                "arm_description": "string",
                "alpha_init": 1.0 if prior_type == PriorTypes.BETA else None,
                "beta_init": 50.0 if prior_type == PriorTypes.BETA else None,
                "mu_init": -10.0 if prior_type == PriorTypes.NORMAL else None,
                "sigma_init": 1.0 if prior_type == PriorTypes.NORMAL else None,
            }
            arms = (
                [arm_spec, arm_spec_2] + [arm_spec for _ in range(num_arms - 2)]
                if num_arms > 2
                else [arm_spec, arm_spec_2]
            )
            return {
                "design_spec": {
                    "experiment_name": "test",
                    "description": "test",
                    "start_date": "2024-01-01T00:00:00+00:00",
                    "end_date": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
                    "experiment_type": "mab_online",
                    "prior_type": prior_type,
                    "reward_type": reward_type,
                    "arms": arms,
                    **autofail_spec,
                }
            }
        case ExperimentsType.MAB_ONLINE_DWH:
            arm_spec = {
                "arm_name": "string",
                "arm_description": "string",
                "alpha_init": 50.0 if prior_type == PriorTypes.BETA else None,
                "beta_init": 1.0 if prior_type == PriorTypes.BETA else None,
                "mu_init": 10.0 if prior_type == PriorTypes.NORMAL else None,
                "sigma_init": 1.0 if prior_type == PriorTypes.NORMAL else None,
            }
            arm_spec_2 = {
                "arm_name": "string",
                "arm_description": "string",
                "alpha_init": 1.0 if prior_type == PriorTypes.BETA else None,
                "beta_init": 50.0 if prior_type == PriorTypes.BETA else None,
                "mu_init": -10.0 if prior_type == PriorTypes.NORMAL else None,
                "sigma_init": 1.0 if prior_type == PriorTypes.NORMAL else None,
            }
            mab_dwh_arms = (
                [arm_spec, arm_spec_2] + [arm_spec for _ in range(num_arms - 2)]
                if num_arms > 2
                else [arm_spec, arm_spec_2]
            )
            return {
                "design_spec": {
                    "experiment_name": "test",
                    "description": "test",
                    "start_date": "2024-01-01T00:00:00+00:00",
                    "end_date": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
                    "experiment_type": "mab_online_dwh",
                    "prior_type": prior_type,
                    "reward_type": reward_type,
                    "arms": mab_dwh_arms,
                    "table_name": table_name or TESTING_DWH_TABLE_NAME,
                    "primary_key": primary_key or "id",
                    "target_field_name": target_field_name,
                    **autofail_spec,
                }
            }
        case ExperimentsType.CMAB_ONLINE:
            arm_spec = {
                "arm_name": "Arm 1",
                "arm_description": "Arm 1",
                "mu_init": 10.0,
                "sigma_init": 1.0,
            }
            arm_spec_2 = {
                "arm_name": "Arm 2",
                "arm_description": "Arm 2",
                "mu_init": -10.0,
                "sigma_init": 1.0,
            }
            cmab_arms = (
                [arm_spec, arm_spec_2] + [arm_spec for _ in range(num_arms - 2)]
                if num_arms > 2
                else [arm_spec, arm_spec_2]
            )
            return {
                "design_spec": {
                    "experiment_name": "test",
                    "description": "test",
                    # Attach UTC tz, but use dates_equal() to compare to respect db storage support
                    "start_date": "2024-01-01T00:00:00+00:00",
                    # default our experiment to end in the future
                    "end_date": (datetime.now(UTC) + timedelta(days=1)).isoformat(),
                    "experiment_type": "cmab_online",
                    "prior_type": prior_type,
                    "reward_type": reward_type,
                    "arms": cmab_arms,
                    "contexts": [
                        {
                            "context_name": "Context 1",
                            "context_description": "Context 1",
                            "value_type": "binary",
                        },
                        {
                            "context_name": "Context 2",
                            "context_description": "Context 2",
                            "value_type": "real-valued",
                        },
                    ],
                    **autofail_spec,
                }
            }
        case _:
            raise ValueError(f"Invalid experiment type: {experiment_type}")


def make_design_spec_clustered(
    *,
    cluster_key: str | None = "cluster_equal",
    desired_n: int | None = 100,
    desired_n_clusters: int | None = 10,
) -> PreassignedFrequentistExperimentSpec:
    if cluster_key is None:
        desired_n_clusters = None
    return PreassignedFrequentistExperimentSpec(
        experiment_type=ExperimentsType.FREQ_PREASSIGNED,
        experiment_name="cluster analyze test",
        description="test",
        table_name="clustered_dwh",
        primary_key="participant_id",
        cluster_key=cluster_key,
        start_date=datetime(2024, 1, 1, tzinfo=UTC),
        end_date=datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC),
        arms=[Arm(arm_name="control", arm_description="C"), Arm(arm_name="treatment", arm_description="T")],
        strata=[],
        metrics=[DesignSpecMetricRequest(field_name="test_score", metric_pct_change=0.1)],
        filters=[],
        desired_n=desired_n,
        desired_n_clusters=desired_n_clusters,
        power=0.8,
        alpha=0.05,
        fstat_thresh=0.2,
    )


def make_create_preassigned_experiment_request(desired_n: int) -> CreateExperimentRequest:
    request = make_createexperimentrequest_json(experiment_type=ExperimentsType.FREQ_PREASSIGNED, desired_n=desired_n)
    return CreateExperimentRequest.model_validate(request)


def make_create_freq_online_experiment_request() -> CreateExperimentRequest:
    request = make_createexperimentrequest_json(experiment_type=ExperimentsType.FREQ_ONLINE)
    return CreateExperimentRequest.model_validate(request)


def make_create_online_bandit_experiment_request(
    experiment_type: ExperimentsType = ExperimentsType.MAB_ONLINE,
    reward_type: LikelihoodTypes = LikelihoodTypes.NORMAL,
    prior_type: PriorTypes = PriorTypes.NORMAL,
    target_field_name: str = "is_onboarded",
    enable_autofail: bool = False,
    autofail_window: int = 24,
    autofail_outcome_value: float = 0.0,
) -> CreateExperimentRequest:
    request = make_createexperimentrequest_json(
        experiment_type=experiment_type,
        prior_type=prior_type,
        reward_type=reward_type,
        target_field_name=target_field_name,
        enable_autofail=enable_autofail,
        autofail_window=autofail_window,
        autofail_outcome_value=autofail_outcome_value,
    )
    return CreateExperimentRequest.model_validate(request)


def make_insertable_experiment(
    datasource: tables.Datasource,
    state: ExperimentState = ExperimentState.COMMITTED,
    *,
    experiment_type: ExperimentsType = ExperimentsType.FREQ_PREASSIGNED,
    prior_type: PriorTypes = PriorTypes.NORMAL,
    reward_type: LikelihoodTypes = LikelihoodTypes.NORMAL,
    table_name: str | None = None,
    primary_key: str | None = None,
    target_field_name: str = "is_onboarded",
    design_spec: DesignSpec | None = None,
) -> tuple[tables.Experiment, DesignSpec]:
    """Make a minimal experiment with arms ready for insertion into the database for tests.

    If a design_spec is not provided, a new design_spec is created using the other arguments.
    An experiment is then created using the spec.  This does not add any power analyses or balance
    checks.
    """
    if design_spec is None:
        request = make_createexperimentrequest_json(
            experiment_type=experiment_type,
            prior_type=prior_type,
            reward_type=reward_type,
            table_name=table_name,
            primary_key=primary_key,
            target_field_name=target_field_name,
        )
        design_spec = TypeAdapter(DesignSpec).validate_python(request["design_spec"])

    experiment_type = design_spec.experiment_type

    stopped_assignments_at: datetime | None = None
    stopped_assignments_reason: StopAssignmentReason | None = None
    if experiment_type == ExperimentsType.FREQ_PREASSIGNED:
        stopped_assignments_at = datetime.now(UTC)
        stopped_assignments_reason = StopAssignmentReason.PREASSIGNED

    # Resolve DWH field types for experiments that bind to a table at design time.
    field_type_map = None
    if experiment_type in {ExperimentsType.FREQ_PREASSIGNED, ExperimentsType.FREQ_ONLINE}:
        assert isinstance(design_spec, PreassignedFrequentistExperimentSpec | OnlineFrequentistExperimentSpec)
        with DwhSession.open(datasource.get_config().dwh) as dwh:
            field_type_map = fetch_fields_or_raise(dwh, design_spec)
    elif experiment_type == ExperimentsType.MAB_ONLINE_DWH:
        assert isinstance(design_spec, MABDwhExperimentSpec)
        with DwhSession.open(datasource.get_config().dwh) as dwh:
            field_type_map = fetch_mab_dwh_fields_or_raise(dwh, design_spec)

    experiment_converter = ExperimentStorageConverter.init_from_components(
        datasource_id=datasource.id,
        organization_id=datasource.organization_id,
        design_spec=design_spec,
        state=state,
        stopped_assignments_at=stopped_assignments_at,
        stopped_assignments_reason=stopped_assignments_reason,
        field_type_map=field_type_map,
    )
    experiment = experiment_converter.get_experiment()
    return experiment, experiment_converter.get_design_spec()


def insert_experiment_and_arms(
    xngin_session: Session,
    datasource: tables.Datasource,
    experiment_type: ExperimentsType = ExperimentsType.FREQ_PREASSIGNED,
    state: ExperimentState = ExperimentState.COMMITTED,
    end_date: datetime | None = None,
    prior_type: PriorTypes = PriorTypes.NORMAL,
    reward_type: LikelihoodTypes = LikelihoodTypes.NORMAL,
    target_field_name: str = "is_onboarded",
) -> tables.Experiment:
    """Creates an experiment and arms and commits them to the database.

    Returns the new ORM experiment object.
    """
    experiment, _ = make_insertable_experiment(
        datasource=datasource,
        state=state,
        experiment_type=experiment_type,
        prior_type=prior_type,
        reward_type=reward_type,
        target_field_name=target_field_name,
    )
    # Override the end date if provided.
    if end_date is not None:
        experiment.end_date = end_date
    xngin_session.add(experiment)
    xngin_session.commit()
    return experiment


def get_experiment_preloaded(session: Session, experiment_id: str) -> tables.Experiment:
    """Loads the experiment with what an experiment_for_full_response dependency brings."""
    preload_options = build_preload_options(
        preload=EXPERIMENT_WEBHOOKS_AND_CONTEXTS,
        nested_preload=[
            EXPERIMENT_FIELDS_WITH_FILTERS,
            EXPERIMENT_JOINED_ARMS_WITH_STATS,
        ],
    )
    stmt = select(tables.Experiment).where(tables.Experiment.id == experiment_id).options(*preload_options)
    return session.scalars(stmt).unique().one()


@dataclass
class MockRow(RowProtocolMixin):
    """Simulate the bits of a sqlalchemy Row that we need here."""

    id: str
    gender: str = "M"
    is_onboarded: bool = True


@pytest.fixture
def sample_table():
    """Create a mock SQLAlchemy table that works with make_create_preassigned_experiment_request()"""
    metadata_obj = MetaData()
    return Table(
        "participants",
        metadata_obj,
        Column("participant_id", String, primary_key=True),
        Column("gender", String),
        Column("is_onboarded", Boolean),
    )


def make_sample_data(n=100):
    """Create mock participant data that works with our sample_table"""
    rs = np.random.default_rng(42)
    return [
        MockRow(
            id=f"p{i}",
            gender=str(rs.choice(["M", "F"])),
            is_onboarded=bool(rs.choice([True, False], p=[0.5, 0.5])),
        )
        for i in range(n)
    ]


def _make_experiment_field(
    field_name: str,
    data_type: DataType,
    *,
    is_unique_id: bool = False,
    is_strata: bool = False,
    metric_pct_change: float | None = None,
    filters: list[tables.ExperimentFilter] | None = None,
) -> tables.ExperimentField:
    """Build a detached ExperimentField suitable for unit-testing without a DB session."""
    field = tables.ExperimentField(
        field_name=field_name,
        data_type=data_type.value,
        is_unique_id=is_unique_id,
        is_strata=is_strata,
        metric_pct_change=metric_pct_change,
    )
    if filters is not None:
        field.experiment_filters = filters
    return field


def _make_experiment(
    experiment_type: ExperimentsType,
    *,
    datasource_table: str | None = "my_table",
    fields: list[tables.ExperimentField] | None = None,
) -> tables.Experiment:
    """Build a detached Experiment suitable for unit-testing without a DB session."""
    exp = tables.Experiment(
        datasource_id="ds-test",
        experiment_type=experiment_type.value,
        datasource_table=datasource_table,
        name="test",
        description="test",
        state="assigned",
        start_date=datetime(2024, 1, 1, tzinfo=UTC),
        end_date=datetime(2025, 1, 1, tzinfo=UTC),
    )
    exp.experiment_fields = fields or []
    return exp


def test_make_schema_from_experiment_non_frequentist_returns_none():
    exp = _make_experiment(ExperimentsType.MAB_ONLINE)
    assert make_schema_from_experiment(exp) is None


def test_make_schema_from_experiment_missing_uid_returns_none():
    # No field has is_unique_id=True, so unique_id_field() returns None.
    exp = _make_experiment(
        ExperimentsType.FREQ_ONLINE,
        fields=[_make_experiment_field("revenue", DataType.DOUBLE_PRECISION, metric_pct_change=0.1)],
    )
    assert make_schema_from_experiment(exp) is None


def test_make_schema_from_experiment_missing_table_returns_none():
    exp = _make_experiment(
        ExperimentsType.FREQ_PREASSIGNED,
        datasource_table=None,
        fields=[_make_experiment_field("id", DataType.INTEGER, is_unique_id=True)],
    )
    assert make_schema_from_experiment(exp) is None


def test_make_schema_from_experiment_builds_participants_schema():
    fields = [
        _make_experiment_field("id", DataType.INTEGER, is_unique_id=True),
        _make_experiment_field("revenue", DataType.DOUBLE_PRECISION, metric_pct_change=0.05),
        _make_experiment_field(
            "country",
            DataType.CHARACTER_VARYING,
            is_strata=True,
            filters=[
                tables.ExperimentFilter(
                    position=1,
                    field_name="country",
                    relation=Relation.INCLUDES,
                    string_values=["US"],
                ),
            ],
        ),
    ]
    exp = _make_experiment(
        ExperimentsType.FREQ_PREASSIGNED,
        datasource_table="my_table",
        fields=fields,
    )

    result = make_schema_from_experiment(exp)

    assert result is not None
    assert result.table_name == "my_table"
    field_names = [f.field_name for f in result.fields]
    assert field_names == ["country", "id", "revenue"]  # sorted by name
    id_fd = next(f for f in result.fields if f.field_name == "id")
    assert id_fd.is_unique_id is True
    assert id_fd.is_filter is False
    revenue_fd = next(f for f in result.fields if f.field_name == "revenue")
    assert revenue_fd.is_metric is True
    assert revenue_fd.is_filter is False
    country_fd = next(f for f in result.fields if f.field_name == "country")
    assert country_fd.is_strata is True
    assert country_fd.is_filter is True


@pytest.mark.parametrize("reorder_arms", [True, False])
def test_create_preassigned_experiment_impl(
    xngin_session: Session,
    testing_datasource,
    sample_table,
    reorder_arms: bool,
):
    """Test implementation of creating a preassigned experiment."""
    participants = make_sample_data(n=100)
    request = make_create_preassigned_experiment_request(desired_n=len(participants))
    spec = cast(PreassignedFrequentistExperimentSpec, request.design_spec)
    expected_design_url = "https://example.com/"
    spec.design_url = HttpUrl(expected_design_url)
    # Add a partial mock PowerResponse just to verify storage
    request.power_analyses = PowerResponse(
        analyses=[
            MetricPowerAnalysis(metric_spec=DesignSpecMetric(field_name="is_onboarded", metric_type=MetricType.BINARY))
        ]
    )

    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, spec)

    response = create_preassigned_experiment_impl(
        request=request.model_copy(deep=True),  # we'll use the original request for assertions
        datasource_id=testing_datasource.datasource_id,
        organization_id=testing_datasource.ds.organization_id,
        dwh_sa_table=sample_table,
        dwh_participants=participants,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=True,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    # Verify response
    experiment_id = response.experiment_id
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED
    assert response.power_analyses is not None
    assert response.power_analyses == request.power_analyses
    # Verify design_spec
    assert response.design_spec.arms[0].arm_id is not None
    assert response.design_spec.arms[1].arm_id is not None
    assert response.design_spec.experiment_name == request.design_spec.experiment_name
    assert response.design_spec.description == request.design_spec.description
    assert response.design_spec.design_url == HttpUrl(expected_design_url)
    assert response.design_spec.start_date == request.design_spec.start_date
    assert response.design_spec.end_date == request.design_spec.end_date
    # although we stratify on target metrics as well in this test, note that the
    # original strata are not augmented with the metric names.
    assert response.design_spec.experiment_type == ExperimentsType.FREQ_PREASSIGNED
    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.table_name == spec.table_name
    assert response.design_spec.primary_key == spec.primary_key
    assert response.design_spec.strata == [Stratum(field_name="gender")]
    # Verify assign_summary
    assert response.assign_summary is not None
    assert response.assign_summary.sample_size == len(participants)
    assert response.assign_summary.balance_check is not None
    assert response.assign_summary.balance_check.balance_ok is True

    # Verify database state
    experiment = get_experiment_preloaded(xngin_session, experiment_id)
    # Reorder storage layout for arms to confirm we're able to retrieve in order according to position.
    if reorder_arms:
        experiment.arms.append(experiment.arms.pop(0))
        xngin_session.commit()
        xngin_session.expunge(experiment)
        experiment = get_experiment_preloaded(xngin_session, experiment.id)

    assert experiment.arms[0].id is not None
    assert experiment.arms[0].name == "control"
    assert experiment.arms[0].position == 1
    assert experiment.arms[1].id is not None
    assert experiment.arms[1].name == "treatment"
    assert experiment.arms[1].position == 2

    assert experiment.experiment_type == ExperimentsType.FREQ_PREASSIGNED
    assert experiment.datasource_table == spec.table_name
    unique_id_field = experiment.unique_id_field()
    assert unique_id_field is not None and unique_id_field.field_name == spec.primary_key
    assert experiment.name == request.design_spec.experiment_name
    assert experiment.description == request.design_spec.description
    assert experiment.design_url == expected_design_url
    assert experiment.state == ExperimentState.ASSIGNED
    assert experiment.datasource_id == testing_datasource.datasource_id
    # This comparison is dependent on whether the db can store tz or not (sqlite does not).
    assert_dates_equal(experiment.start_date, request.design_spec.start_date)
    assert_dates_equal(experiment.end_date, request.design_spec.end_date)

    # Verify that experiment_fields were stored correctly (see defaults in make_createexperimentrequest_json)
    experiment_fields = experiment.experiment_fields
    assert len(experiment_fields) == 3
    unique_id_field = next((f for f in experiment_fields if f.is_unique_id), None)
    assert unique_id_field is not None
    assert unique_id_field.data_type == "bigint"
    gender_field = next((f for f in experiment_fields if f.field_name == "gender"), None)
    assert gender_field is not None
    assert gender_field.is_strata
    assert gender_field.data_type == "character varying"
    is_onboarded_field = next((f for f in experiment_fields if f.field_name == "is_onboarded"), None)
    assert is_onboarded_field is not None
    assert is_onboarded_field.metric_pct_change == 0.1
    assert is_onboarded_field.data_type == "boolean"

    # Verify stats parameters were stored correctly
    assert isinstance(request.design_spec, PreassignedFrequentistExperimentSpec)
    assert experiment.power == request.design_spec.power
    assert experiment.alpha == request.design_spec.alpha
    assert experiment.fstat_thresh == request.design_spec.fstat_thresh
    assert experiment.desired_n == request.design_spec.desired_n
    converter = ExperimentStorageConverter(experiment)
    assert converter.get_power_response() == response.power_analyses
    # Verify design_spec was stored correctly.
    rehydrated_design_spec = converter.get_design_spec()
    assert rehydrated_design_spec == response.design_spec

    # Verify assignments were created
    assignments = (
        xngin_session.scalars(select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment.id))
    ).all()
    assert len(assignments) == len(participants)
    # Verify all participant IDs in the db are the participants in the request
    assignment_participant_ids = {a.participant_id for a in assignments}
    assert assignment_participant_ids == {p.id for p in participants}
    assert len(assignment_participant_ids) == len(participants)

    # Verify arms were created in database
    arms = (
        xngin_session.scalars(
            select(tables.Arm).where(tables.Arm.experiment_id == experiment.id).order_by(tables.Arm.position)
        )
    ).all()
    assert len(arms) == 2
    arm_ids = {arm.id for arm in arms}
    expected_arm_ids = {response_arm.arm_id for response_arm in response.design_spec.arms}
    assert arm_ids == expected_arm_ids
    # Verify arm positions were stored correctly
    for i, (req_arm, db_arm) in enumerate(zip(request.design_spec.arms, arms, strict=True)):
        assert db_arm.position == i + 1
        assert req_arm.arm_name == db_arm.name
        assert db_arm.arm_weight is None

    # Check one assignment to see if it looks roughly right
    sample_assignment = assignments[0]
    assert sample_assignment.experiment_id == experiment.id
    assert sample_assignment.arm_id in (arm.arm_id for arm in response.design_spec.arms)
    # Verify strata information
    assert len(sample_assignment.strata) == 2  # our metric by default and the original strata
    assert sample_assignment.strata[0]["field_name"] == "gender"
    assert sample_assignment.strata[1]["field_name"] == "is_onboarded"

    # Check for approximate balance in arm assignments
    arm1_id = response.design_spec.arms[0].arm_id
    arm2_id = response.design_spec.arms[1].arm_id
    num_control = sum(1 for a in assignments if a.arm_id == arm1_id)
    num_treat = sum(1 for a in assignments if a.arm_id == arm2_id)
    # Allow for group sizes to be unequal by up to 2.
    assert abs(num_control - num_treat) <= 2


def test_create_preassigned_experiment_impl_cluster_assignment(xngin_session, testing_datasource):
    """Preassigned create with cluster_key assigns all members of a cluster to the same arm."""
    design_spec = make_design_spec_clustered()
    request = CreateExperimentRequest(design_spec=design_spec)
    assert design_spec.desired_n is not None
    assert design_spec.cluster_key is not None

    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, design_spec)
        participant_result = dwh.get_participants(
            design_spec.table_name,
            select_columns={design_spec.primary_key, design_spec.cluster_key, "test_score"},
            filters=design_spec.filters,
            n=design_spec.desired_n,
        )
        sa_table = participant_result.sa_table
        dwh_participants = participant_result.participants

    assert dwh_participants is not None
    response = create_preassigned_experiment_impl(
        request=request,
        datasource_id=testing_datasource.ds.id,
        organization_id=testing_datasource.ds.organization_id,
        dwh_sa_table=sa_table,
        dwh_participants=dwh_participants,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    # Verify that each participant in a cluster was assigned to the same arm.
    assignment_rows = (
        xngin_session.scalars(
            select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == response.experiment_id)
        )
    ).all()
    participant_to_arm = {row.participant_id: row.arm_id for row in assignment_rows}
    cluster_to_arms: dict[str, set[str]] = defaultdict(set)
    for participant in dwh_participants:
        participant_id = str(getattr(participant, design_spec.primary_key))
        cluster_id = str(getattr(participant, design_spec.cluster_key))
        cluster_to_arms[cluster_id].add(participant_to_arm[participant_id])

    assert len(cluster_to_arms) > 1
    assert all(len(arm_ids) == 1 for arm_ids in cluster_to_arms.values())
    assert len(set.union(*cluster_to_arms.values())) == 2

    # Verify the assign_summary matches the cluster and arm counts derived from the raw assignments.
    arm_to_clusters: dict[str, set[str]] = defaultdict(set)
    arm_participant_counts: dict[str, int] = defaultdict(int)
    for row in assignment_rows:
        assert row.cluster_key is not None
        arm_to_clusters[row.arm_id].add(row.cluster_key)
        arm_participant_counts[row.arm_id] += 1

    create_summary = response.assign_summary
    assert create_summary is not None
    assert create_summary.arm_sizes is not None
    total_clusters = 0
    total_participants = 0
    for arm_size in create_summary.arm_sizes:
        arm_id = arm_size.arm.arm_id
        assert arm_id is not None
        assert arm_size.size == arm_participant_counts[arm_id]
        assert arm_size.cluster_count is not None
        assert arm_size.cluster_count == len(arm_to_clusters[arm_id])
        total_clusters += arm_size.cluster_count
        total_participants += arm_size.size
        # The returned summary counts should also match the persisted arm_stats counts.
        arm_stat = xngin_session.get(tables.ArmStats, arm_id)
        assert arm_stat is not None
        assert arm_stat.population == arm_size.size
        assert arm_stat.cluster_count == arm_size.cluster_count
    # Total clusters and participants seen should equal those in the original dwh_participants
    assert total_clusters == len(cluster_to_arms)
    assert total_participants == len(dwh_participants)

    # Reading back the experiment should match the creation-time summary.
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    get_response = get_experiment_impl(experiment)
    get_summary = get_response.assign_summary
    assert get_summary is not None
    assert get_summary.arm_sizes is not None
    for create_arm, get_arm in zip(create_summary.arm_sizes, get_summary.arm_sizes, strict=True):
        assert create_arm.arm.arm_id == get_arm.arm.arm_id
        assert create_arm.size == get_arm.size
        assert create_arm.cluster_count == get_arm.cluster_count
    for arm_size in get_summary.arm_sizes:
        arm_id = arm_size.arm.arm_id
        assert arm_id is not None
        assert arm_size.cluster_count is not None
        assert arm_size.cluster_count == len(arm_to_clusters[arm_id])


def test_create_experiment_impl_clustered_rejects_empty_eligible_cohort(xngin_session, testing_datasource):
    design_spec = make_design_spec_clustered()
    design_spec.filters = [Filter(field_name="cluster_equal", relation=Relation.INCLUDES, value=[-1])]
    request = CreateExperimentRequest(design_spec=design_spec)

    with pytest.raises(LateValidationError, match="Preassigned experiments must have eligible participants data"):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            random_state=42,
            validated_webhooks=[],
        )


def test_create_experiment_impl_uses_one_warehouse_session(xngin_session, testing_datasource, mocker):
    """Field validation and the participants query share one connection and one reflection."""
    connect = mocker.spy(DwhSession, "_connect_blocking")
    reflect = mocker.spy(DwhSession, "_reflect_table_blocking")
    design_spec = make_design_spec_clustered(cluster_key="cluster_equal", desired_n=999, desired_n_clusters=3)

    create_experiment_impl(
        request=CreateExperimentRequest(design_spec=design_spec),
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    assert connect.call_count == 1
    assert reflect.call_count == 1


def test_create_experiment_impl_clustered_samples_clusters(xngin_session, testing_datasource):
    """Clustered preassigned creation samples clusters, then includes every participant in each sampled cluster."""
    design_spec = make_design_spec_clustered(
        cluster_key="cluster_equal",
        desired_n=999,
        desired_n_clusters=3,
    )
    request = CreateExperimentRequest(design_spec=design_spec)

    response = create_experiment_impl(
        request=request,
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.desired_n == 999
    assert response.design_spec.desired_n_clusters == 3
    assert response.assign_summary is not None
    assert response.assign_summary.arm_sizes is not None
    assert response.assign_summary.sample_size == 30
    assert sum(arm_size.cluster_count or 0 for arm_size in response.assign_summary.arm_sizes) == 3

    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    assert experiment.desired_n == 999
    assert experiment.desired_n_clusters == 3
    rehydrated_design_spec = ExperimentStorageConverter(experiment).get_design_spec()
    assert isinstance(rehydrated_design_spec, PreassignedFrequentistExperimentSpec)
    assert rehydrated_design_spec.desired_n_clusters == 3

    assignments = (
        xngin_session.scalars(
            select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == response.experiment_id)
        )
    ).all()
    assert len(assignments) == 30

    ids_by_cluster: dict[str, set[int]] = defaultdict(set)
    arms_by_cluster: dict[str, set[str]] = defaultdict(set)
    for assignment in assignments:
        assert assignment.cluster_key is not None
        ids_by_cluster[assignment.cluster_key].add(int(assignment.participant_id))
        arms_by_cluster[assignment.cluster_key].add(assignment.arm_id)

    assert len(ids_by_cluster) == 3
    # Verify every participant in each sampled cluster was assigned.
    for cluster_key, participant_ids in ids_by_cluster.items():
        cluster_id = int(cluster_key)
        # We know the cluster_equal column has 10 participants per cluster per tools/generated_clustered_data.py.
        assert participant_ids == set(range(cluster_id * 10, cluster_id * 10 + 10))
    # Each cluster should be tied to exactly 1 arm only.
    assert all(len(arm_ids) == 1 for arm_ids in arms_by_cluster.values())


def _create_clustered_preassigned_experiment(
    xngin_session: Session,
    testing_datasource,
    *,
    cluster_key: str | None = "cluster_equal",
    metric_name: str = "test_score",
) -> tables.Experiment:
    design_spec = make_design_spec_clustered(cluster_key=cluster_key)
    request = CreateExperimentRequest(design_spec=design_spec)
    assert design_spec.desired_n is not None

    select_columns = {design_spec.primary_key, metric_name}
    if cluster_key is not None:
        select_columns.add(cluster_key)
    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, design_spec)
        participant_result = dwh.get_participants(
            design_spec.table_name,
            select_columns=select_columns,
            filters=design_spec.filters,
            n=design_spec.desired_n,
        )
        sa_table = participant_result.sa_table
        dwh_participants = participant_result.participants

    assert dwh_participants is not None
    response = create_preassigned_experiment_impl(
        request=request,
        datasource_id=testing_datasource.ds.id,
        organization_id=testing_datasource.ds.organization_id,
        dwh_sa_table=sa_table,
        dwh_participants=dwh_participants,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )
    return get_experiment_preloaded(xngin_session, response.experiment_id)


def test_analyze_experiment_freq_impl_with_cluster_key(
    xngin_session,
    testing_datasource,
    use_deterministic_participants,
):
    """``analyze_experiment_freq_impl`` uses cluster-robust SEs when the experiment has a cluster key.

    Uses ``clustered_dwh`` with ``cluster_powerlaw`` and metric ``test_score`` (ICC ~0.20 on that
    cluster id per ``tools/generate_clustered_data.py``). Runs analysis twice on the same
    assignments and outcomes: first with cluster-robust SEs, then after clearing ``is_cluster_key``
    on the experiment field so the second pass uses only basic heteroskedasticity-robust SEs.
    Expect coefficients to be the same, but CRSE should usually be larger than HC1 SE in this case.
    """
    dsconfig = testing_datasource.ds.get_config()
    experiment = _create_clustered_preassigned_experiment(
        xngin_session,
        testing_datasource,
        cluster_key="cluster_powerlaw",
        metric_name="test_score",
    )
    baseline_arm_id = experiment.arms[0].id
    treatment_arm_id = experiment.arms[1].id
    metrics = [DesignSpecMetricRequest(field_name="test_score", metric_pct_change=0.1)]

    crse_analysis = analyze_experiment_freq_impl(xngin_session, dsconfig, experiment, baseline_arm_id, metrics)
    crse_treatment = next(a for a in crse_analysis.metric_analyses[0].arm_analyses if a.arm_id == treatment_arm_id)
    assert crse_treatment.std_error is not None
    assert not np.isnan(crse_treatment.std_error)
    assert crse_treatment.std_error > 0

    # Same assignments/outcomes; uses HC1 instead of cluster-robust SEs. Unsets is_cluster_key only
    # so cluster_key_field() is None on re-analysis.
    field = experiment.cluster_key_field()
    assert field is not None
    field.is_cluster_key = False

    hc1_analysis = analyze_experiment_freq_impl(xngin_session, dsconfig, experiment, baseline_arm_id, metrics)
    hc1_treatment = next(a for a in hc1_analysis.metric_analyses[0].arm_analyses if a.arm_id == treatment_arm_id)
    assert hc1_treatment.std_error is not None
    assert not np.isnan(hc1_treatment.std_error)
    assert hc1_treatment.std_error > 0
    assert crse_treatment.estimate == hc1_treatment.estimate
    assert crse_treatment.std_error > hc1_treatment.std_error


def _insert_arm_assignments(xngin_session: Session, experiment_id: str, rows: Sequence[tuple[str, str, str | None]]):
    """Inserts (arm_id, participant_id, cluster_key) rows into arm_assignments."""
    xngin_session.execute(
        insert(tables.ArmAssignment),
        [
            {
                "experiment_id": experiment_id,
                "arm_id": arm_id,
                "participant_id": participant_id,
                "cluster_key": cluster_key,
                "strata": [],
            }
            for arm_id, participant_id, cluster_key in rows
        ],
    )
    xngin_session.commit()


def test_read_assignments_efficiently(xngin_session: Session):
    experiment_id = tables.experiment_id_factory()
    rows = [("arm_0", "p0", None), ("arm_1", "p1", None), ("arm_0", "p2", None), ("arm_1", "p3", None)]
    _insert_arm_assignments(xngin_session, experiment_id, rows)

    read_ids, df = experiments_common.read_assignments_efficiently(xngin_session, experiment_id)

    assert sorted(read_ids) == ["p0", "p1", "p2", "p3"]
    assert list(df.columns) == ["arm_id", "participant_id"]
    assert sorted(zip(df["arm_id"], df["participant_id"], strict=True)) == sorted((a, p) for a, p, _ in rows)
    # The participant ID list shares string objects with the DataFrame, and each arm ID is stored once.
    assert all(a is b for a, b in zip(read_ids, df["participant_id"], strict=True))
    assert len({id(arm_id) for arm_id in df["arm_id"]}) == 2


def test_read_assignments_efficiently_returns_null_cluster_keys_as_none(xngin_session: Session):
    experiment_id = tables.experiment_id_factory()
    _insert_arm_assignments(xngin_session, experiment_id, [("arm_0", "p1", None), ("arm_1", "p2", "c2")])

    _, df = experiments_common.read_assignments_efficiently(xngin_session, experiment_id, include_cluster_key=True)

    assert list(df.columns) == ["arm_id", "participant_id", "cluster_key"]
    assert dict(zip(df["participant_id"], df["cluster_key"], strict=True)) == {"p1": None, "p2": "c2"}


@pytest.mark.parametrize("include_cluster_key", [False, True])
def test_read_assignments_efficiently_with_no_assignments(xngin_session: Session, include_cluster_key: bool):
    read_ids, df = experiments_common.read_assignments_efficiently(
        xngin_session, tables.experiment_id_factory(), include_cluster_key=include_cluster_key
    )

    assert read_ids == []
    assert df.empty
    expected_columns = ["arm_id", "participant_id"]
    if include_cluster_key:
        expected_columns.append("cluster_key")
    assert list(df.columns) == expected_columns


def test_create_preassigned_experiment_impl_raises_on_duplicate_ids(
    xngin_session: Session,
    testing_datasource,
    sample_table,
):
    """Test that create_preassigned_experiment_impl raises LateValidationError for duplicate participant IDs."""
    request = make_create_preassigned_experiment_request(desired_n=1)

    # Create mock participants with a duplicate ID
    participants_with_duplicate = [
        MockRow(id="id_1", gender="M", is_onboarded=True),
        MockRow(id="id_2", gender="F", is_onboarded=False),
        MockRow(id="id_1", gender="F", is_onboarded=True),  # Duplicate ID
    ]

    spec = cast(PreassignedFrequentistExperimentSpec, request.design_spec)
    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, spec)

    with pytest.raises(LateValidationError, match="Duplicate participant ID found after filtering:"):
        create_preassigned_experiment_impl(
            request=request,
            datasource_id=testing_datasource.datasource_id,
            organization_id=testing_datasource.ds.organization_id,
            dwh_sa_table=sample_table,
            dwh_participants=participants_with_duplicate,
            random_state=42,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            validated_webhooks=[],
            field_type_map=field_type_map,
        )


def test_create_preassigned_experiment_impl_with_unbalanced_arms(
    xngin_session: Session,
    testing_datasource,
    sample_table,
):
    participants = make_sample_data(n=100)
    request = make_create_preassigned_experiment_request(desired_n=len(participants))
    spec = cast(PreassignedFrequentistExperimentSpec, request.design_spec)
    expected_weights = [20.0, 80.0]
    spec.arms[0].arm_weight = expected_weights[0]
    spec.arms[1].arm_weight = expected_weights[1]

    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, spec)

    response = create_preassigned_experiment_impl(
        request=request,
        datasource_id=testing_datasource.datasource_id,
        organization_id=testing_datasource.ds.organization_id,
        dwh_sa_table=sample_table,
        dwh_participants=participants,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=True,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    experiment_id = response.experiment_id
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED
    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.get_validated_arm_weights() == expected_weights

    # Verify assignments were created with correct proportions
    assignments = (
        xngin_session.scalars(select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment_id))
    ).all()
    assert len(assignments) == len(participants)

    # Check for unbalanced arm assignments
    arm1_id = response.design_spec.arms[0].arm_id
    arm2_id = response.design_spec.arms[1].arm_id
    num_control = sum(1 for a in assignments if a.arm_id == arm1_id)
    num_treat = sum(1 for a in assignments if a.arm_id == arm2_id)

    assert num_control / len(participants) == pytest.approx(0.19)
    assert num_treat / len(participants) == pytest.approx(0.81)

    # Verify arm weights were stored correctly on individual arms
    experiment = get_experiment_preloaded(xngin_session, experiment_id)
    assert [arm.arm_weight for arm in experiment.arms] == expected_weights
    # verify arm positions were stored correctly
    for i, (arm, db_arm) in enumerate(zip(request.design_spec.arms, experiment.arms, strict=True), start=1):
        assert db_arm.position == i
        assert arm.arm_name == db_arm.name
        assert arm.arm_weight == db_arm.arm_weight


def test_create_preassigned_experiment_impl_with_three_unbalanced_arms(
    xngin_session: Session,
    testing_datasource,
    sample_table,
):
    participants = make_sample_data(n=150)
    request = make_create_preassigned_experiment_request(desired_n=len(participants))
    spec = cast(PreassignedFrequentistExperimentSpec, request.design_spec)
    # Add a 3rd arm and then override weights
    spec.arms = [*spec.arms, Arm(arm_name="T2", arm_description="T2")]
    expected_weights = [20.0, 20.0, 60.0]
    spec.arms[0].arm_weight = expected_weights[0]
    spec.arms[1].arm_weight = expected_weights[1]
    spec.arms[2].arm_weight = expected_weights[2]

    with DwhSession.open(testing_datasource.ds.get_config().dwh) as dwh:
        field_type_map = fetch_fields_or_raise(dwh, spec)

    response = create_preassigned_experiment_impl(
        request=request,
        datasource_id=testing_datasource.datasource_id,
        organization_id=testing_datasource.ds.organization_id,
        dwh_sa_table=sample_table,
        dwh_participants=participants,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    experiment_id = response.experiment_id
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED
    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.get_validated_arm_weights() == expected_weights
    assert len(response.design_spec.arms) == 3

    # Verify assignments were created with correct proportions
    assignments = (
        xngin_session.scalars(select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment_id))
    ).all()
    assert len(assignments) == len(participants)

    # Check for unbalanced arm assignments
    arm1_id = response.design_spec.arms[0].arm_id
    arm2_id = response.design_spec.arms[1].arm_id
    arm3_id = response.design_spec.arms[2].arm_id
    num_arm1 = sum(1 for a in assignments if a.arm_id == arm1_id)
    num_arm2 = sum(1 for a in assignments if a.arm_id == arm2_id)
    num_arm3 = sum(1 for a in assignments if a.arm_id == arm3_id)

    assert num_arm1 / len(participants) == pytest.approx(0.2, rel=0.05)
    assert num_arm2 / len(participants) == pytest.approx(0.2, rel=0.05)
    assert num_arm3 / len(participants) == pytest.approx(0.6, rel=0.05)

    # Verify arm weights were stored correctly on individual arms
    experiment = get_experiment_preloaded(xngin_session, experiment_id)
    assert [arm.arm_weight for arm in experiment.arms] == expected_weights
    # verify arm positions were stored correctly
    for i, (arm, db_arm) in enumerate(zip(request.design_spec.arms, experiment.arms, strict=True), start=1):
        assert db_arm.position == i
        assert arm.arm_name == db_arm.name
        assert arm.arm_weight == db_arm.arm_weight


def test_create_freq_online_experiment_impl_experiments_fields_are_correctly_stored(
    xngin_session: Session,
    testing_datasource,
):
    """Test creating a freq online experiment with filters, metrics, and strata are correctly stored."""
    experiment_request = CreateExperimentRequest(
        design_spec=OnlineFrequentistExperimentSpec(
            experiment_type="freq_online",
            experiment_name="Test Experiment with Filters",
            description="Testing field storage",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 31, 23, 59, 59, tzinfo=UTC),
            table_name="dwh",
            primary_key="id",
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            metrics=[
                DesignSpecMetricRequest(field_name="current_income", metric_pct_change=5),
                DesignSpecMetricRequest(field_name="is_engaged", metric_target=0.5),
            ],
            strata=[
                Stratum(field_name="ethnicity"),
                Stratum(field_name="baseline_income"),
            ],
            filters=[
                Filter(field_name="gender", relation=Relation.INCLUDES, value=["Male"]),
                Filter(field_name="current_income", relation=Relation.BETWEEN, value=[0.0, 100000.0]),
                Filter(field_name="is_engaged", relation=Relation.INCLUDES, value=[True, None]),
                Filter(field_name="id", relation=Relation.EXCLUDES, value=[9007199254740993, None]),
                Filter(field_name="sample_date", relation=Relation.BETWEEN, value=["2024-01-01", "2026-01-01"]),
                Filter(
                    field_name="uuid_filter", relation=Relation.EXCLUDES, value=["123e4567-e89b-12d3-a456-426614174000"]
                ),
            ],
        ),
        webhooks=[],
    )

    # Fake our field type map. Normally extracted from datasource schema.
    field_type_map: dict[str, DataType] = {
        "participant_id": DataType.CHARACTER_VARYING,
        "gender": DataType.CHARACTER_VARYING,
        "is_engaged": DataType.BOOLEAN,
        "current_income": DataType.DOUBLE_PRECISION,
        "baseline_income": DataType.NUMERIC,
        "ethnicity": DataType.CHARACTER_VARYING,
        "id": DataType.BIGINT,
        "sample_date": DataType.DATE,
        "uuid_filter": DataType.UUID,
    }

    response = create_freq_online_experiment_impl(
        request=experiment_request,
        datasource_id=testing_datasource.datasource_id,
        organization_id=testing_datasource.ds.organization_id,
        xngin_session=xngin_session,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    # Verify API response
    assert response.experiment_id is not None
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED
    assert response.power_analyses is None

    assert isinstance(response.design_spec, OnlineFrequentistExperimentSpec)
    assert response.design_spec.table_name == "dwh"
    assert response.design_spec.primary_key == "id"
    assert response.design_spec.experiment_name == experiment_request.design_spec.experiment_name
    assert response.design_spec.description == experiment_request.design_spec.description
    assert response.design_spec.start_date == experiment_request.design_spec.start_date
    assert response.design_spec.end_date == experiment_request.design_spec.end_date
    assert all(arm.arm_id is not None for arm in response.design_spec.arms)
    assert all(arm.arm_name in {"control", "treatment"} for arm in response.design_spec.arms)
    assert len(response.design_spec.metrics) == 2
    assert response.design_spec.metrics[0].field_name == "current_income"
    assert response.design_spec.metrics[0].metric_pct_change == 5
    assert response.design_spec.metrics[1].field_name == "is_engaged"
    assert response.design_spec.metrics[1].metric_target == 0.5
    assert len(response.design_spec.strata) == 2
    assert response.design_spec.strata[0].field_name == "ethnicity"
    assert response.design_spec.strata[1].field_name == "baseline_income"
    assert len(response.design_spec.filters) == 6
    assert response.design_spec.filters[0].field_name == "gender"
    assert response.design_spec.filters[0].relation == Relation.INCLUDES
    assert response.design_spec.filters[0].value == ["Male"]
    assert response.design_spec.filters[1].field_name == "current_income"
    assert response.design_spec.filters[1].relation == Relation.BETWEEN
    assert response.design_spec.filters[1].value == [0.0, 100000.0]
    assert response.design_spec.filters[2].field_name == "is_engaged"
    assert response.design_spec.filters[2].relation == Relation.INCLUDES
    assert response.design_spec.filters[2].value == [True, None]
    assert response.design_spec.filters[3].field_name == "id"
    assert response.design_spec.filters[3].relation == Relation.EXCLUDES
    assert response.design_spec.filters[3].value == ["9007199254740993", None]
    assert response.design_spec.filters[4].field_name == "sample_date"
    assert response.design_spec.filters[4].relation == Relation.BETWEEN
    assert response.design_spec.filters[4].value == ["2024-01-01", "2026-01-01"]
    assert response.design_spec.filters[5].field_name == "uuid_filter"
    assert response.design_spec.filters[5].relation == Relation.EXCLUDES
    assert response.design_spec.filters[5].value == ["123e4567-e89b-12d3-a456-426614174000"]

    assert response.assign_summary is not None
    assert response.assign_summary.sample_size == 0
    assert response.assign_summary.balance_check is None
    assert response.assign_summary.arm_sizes is not None
    assert all(arm_size.size == 0 for arm_size in response.assign_summary.arm_sizes)

    # Verify database state of fields
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    assert len(experiment.experiment_filters) == 6
    assert len(experiment.experiment_fields) == 8
    unique_id_field = next(f for f in experiment.experiment_fields if f.field_name == "id")
    assert unique_id_field.data_type == "bigint"
    assert unique_id_field.is_unique_id
    assert unique_id_field.experiment_filters[0].relation == Relation.EXCLUDES
    assert unique_id_field.experiment_filters[0].numeric_values == [(2 << 52) + 1, None]
    assert unique_id_field.experiment_filters[0].position == 4
    current_income_field = next(f for f in experiment.experiment_fields if f.field_name == "current_income")
    assert current_income_field.data_type == "double precision"
    assert current_income_field.metric_pct_change == 5
    assert current_income_field.is_primary_metric
    assert current_income_field.experiment_filters[0].relation == Relation.BETWEEN
    assert current_income_field.experiment_filters[0].numeric_values == [0.0, 100000.0]
    assert current_income_field.experiment_filters[0].position == 2
    is_engaged_field = next(f for f in experiment.experiment_fields if f.field_name == "is_engaged")
    assert is_engaged_field.data_type == "boolean"
    assert is_engaged_field.metric_target == 0.5
    assert not is_engaged_field.is_primary_metric
    assert is_engaged_field.experiment_filters[0].relation == Relation.INCLUDES
    assert is_engaged_field.experiment_filters[0].boolean_values == [1, None]
    assert is_engaged_field.experiment_filters[0].position == 3
    ethnicity_field = next(f for f in experiment.experiment_fields if f.field_name == "ethnicity")
    assert ethnicity_field.data_type == "character varying"
    assert ethnicity_field.is_strata
    assert not ethnicity_field.experiment_filters
    baseline_income_field = next(f for f in experiment.experiment_fields if f.field_name == "baseline_income")
    assert baseline_income_field.data_type == "numeric"
    assert baseline_income_field.is_strata
    assert not baseline_income_field.experiment_filters
    gender_field = next(f for f in experiment.experiment_fields if f.field_name == "gender")
    assert gender_field.data_type == "character varying"
    assert gender_field.experiment_filters[0].relation == Relation.INCLUDES
    assert gender_field.experiment_filters[0].string_values == ["Male"]
    assert gender_field.experiment_filters[0].position == 1
    sample_date_field = next(f for f in experiment.experiment_fields if f.field_name == "sample_date")
    assert sample_date_field.data_type == "date"
    assert sample_date_field.experiment_filters[0].relation == Relation.BETWEEN
    assert sample_date_field.experiment_filters[0].string_values == ["2024-01-01", "2026-01-01"]
    assert sample_date_field.experiment_filters[0].position == 5
    uuid_filter_field = next(f for f in experiment.experiment_fields if f.field_name == "uuid_filter")
    assert uuid_filter_field.data_type == "uuid"
    assert uuid_filter_field.experiment_filters[0].relation == Relation.EXCLUDES
    assert uuid_filter_field.experiment_filters[0].string_values == ["123e4567-e89b-12d3-a456-426614174000"]
    assert uuid_filter_field.experiment_filters[0].position == 6


def test_integer_filter_values_round_trip_as_ints(xngin_session: Session, testing_datasource):
    """INTEGER filter values are stored as NUMERIC and must come back as ints, not floats."""
    experiment_request = CreateExperimentRequest(
        design_spec=OnlineFrequentistExperimentSpec(
            experiment_type="freq_online",
            experiment_name="Test Experiment with Integer Filters",
            description="Testing integer filter storage",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 31, 23, 59, 59, tzinfo=UTC),
            table_name="dwh",
            primary_key="id",
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            metrics=[DesignSpecMetricRequest(field_name="current_income", metric_pct_change=5)],
            strata=[],
            filters=[
                Filter(field_name="age", relation=Relation.BETWEEN, value=[18, None]),
                Filter(field_name="age", relation=Relation.INCLUDES, value=[25, 30, None]),
            ],
        ),
        webhooks=[],
    )
    field_type_map = {
        "id": DataType.BIGINT,
        "current_income": DataType.DOUBLE_PRECISION,
        "age": DataType.INTEGER,
    }
    response = create_freq_online_experiment_impl(
        request=experiment_request,
        datasource_id=testing_datasource.datasource_id,
        organization_id=testing_datasource.ds.organization_id,
        xngin_session=xngin_session,
        validated_webhooks=[],
        field_type_map=field_type_map,
    )

    # Drop the in-memory objects so the filters are reloaded from the database.
    xngin_session.expire_all()
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    filters = ExperimentStorageConverter(experiment).get_design_spec_filters()

    assert [f.value for f in filters] == [[18, None], [25, 30, None]]
    assert all(type(v) is int for f in filters for v in f.value if v is not None)
    assert passes_filters({"age": 25}, field_type_map, filters)
    assert not passes_filters({"age": 26}, field_type_map, filters)


@pytest.mark.parametrize("reorder_arms", [True, False])
def test_create_experiment_impl_for_freq_online_with_unbalanced_arms(
    xngin_session,
    testing_datasource,
    reorder_arms: bool,
):
    request = make_createexperimentrequest_json(experiment_type=ExperimentsType.FREQ_ONLINE)
    expected_weights = [100 * 1 / 3, 100 * 2 / 3]
    request["design_spec"]["arms"][0]["arm_weight"] = expected_weights[0]
    request["design_spec"]["arms"][1]["arm_weight"] = expected_weights[1]
    request = CreateExperimentRequest.model_validate(request)

    response = create_experiment_impl(
        request=request,
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    assert isinstance(response.design_spec, OnlineFrequentistExperimentSpec)
    assert response.design_spec.get_validated_arm_weights() == expected_weights

    # Verify database state
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    assert [arm.arm_weight for arm in experiment.arms] == expected_weights

    # Verify that experiment_fields were stored correctly (see defaults in make_createexperimentrequest_json)
    experiment_fields = experiment.experiment_fields
    assert len(experiment_fields) == 3
    unique_id_field = next((f for f in experiment_fields if f.is_unique_id), None)
    assert unique_id_field is not None
    assert unique_id_field.data_type == "bigint"
    gender_field = next((f for f in experiment_fields if f.field_name == "gender"), None)
    assert gender_field is not None
    assert gender_field.is_strata
    assert gender_field.data_type == "character varying"
    is_onboarded_field = next((f for f in experiment_fields if f.field_name == "is_onboarded"), None)
    assert is_onboarded_field is not None
    assert is_onboarded_field.metric_pct_change == 0.1
    assert is_onboarded_field.data_type == "boolean"

    # Reorder arms as storage layout to break test assumptions.
    if reorder_arms:
        experiment.arms.append(experiment.arms.pop(0))
        xngin_session.commit()
        xngin_session.expunge(experiment)
        experiment = get_experiment_preloaded(xngin_session, experiment.id)

    # and the rehydrated design spec
    converter = ExperimentStorageConverter(experiment)
    design_spec = converter.get_design_spec()
    assert isinstance(design_spec, OnlineFrequentistExperimentSpec)
    assert design_spec.get_validated_arm_weights() == expected_weights
    # verify arm positions were stored correctly.
    # This assertion variation does not assume retrieval order is the same as insertion:
    for i, req_arm in enumerate(request.design_spec.arms, start=1):
        db_arm = next(arm for arm in experiment.arms if arm.name == req_arm.arm_name)
        assert db_arm.position == i
        assert req_arm.arm_weight == db_arm.arm_weight


@pytest.mark.parametrize(
    ("experiment_type", "filters", "match"),
    [
        (
            ExperimentsType.FREQ_ONLINE,
            [Filter(field_name="uuid_filter", relation=Relation.INCLUDES, value=[1])],
            "must be a valid UUID string",
        ),
        (
            ExperimentsType.FREQ_ONLINE,
            [Filter(field_name="uuid_filter", relation=Relation.INCLUDES, value=["not_a_uuid"])],
            "UUID input must be a valid UUID string",
        ),
        (
            ExperimentsType.FREQ_PREASSIGNED,
            [Filter(field_name="gender", relation=Relation.INCLUDES, value=[1])],
            "varchar input is not a string",
        ),
        (
            ExperimentsType.FREQ_PREASSIGNED,
            [Filter(field_name="is_onboarded", relation=Relation.INCLUDES, value=[1])],
            "input is not a boolean",
        ),
        (
            ExperimentsType.FREQ_PREASSIGNED,
            [Filter(field_name="missing_field", relation=Relation.INCLUDES, value=["value"])],
            r"Your request refers to columns that do not exist in the table: missing_field",
        ),
    ],
)
def test_create_experiment_impl_for_freq_raises_on_bad_filters(
    xngin_session: Session,
    testing_datasource,
    experiment_type: ExperimentsType,
    filters: list[Filter],
    match: str | None,
):
    """Test that validate_filter_value is being called correctly during experiment creation."""
    request = make_createexperimentrequest_json(experiment_type=experiment_type, desired_n=1)
    request = CreateExperimentRequest.model_validate(request)
    # Attach test filters
    assert isinstance(request.design_spec, PreassignedFrequentistExperimentSpec | OnlineFrequentistExperimentSpec)
    request.design_spec.filters = filters

    with pytest.raises(LateValidationError, match=match):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            random_state=42,
            validated_webhooks=[],
        )


def test_create_experiment_impl_for_freq_online(xngin_session, testing_datasource):
    """Test implementation of creating an online experiment."""
    request = make_create_freq_online_experiment_request()
    assert isinstance(request.design_spec, OnlineFrequentistExperimentSpec)
    request.design_spec.desired_n = 500

    response = create_experiment_impl(
        request=request.model_copy(deep=True),
        datasource=testing_datasource.ds,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=True,
        validated_webhooks=[],
    )
    # Verify response
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED

    # Verify design_spec
    req_online_spec = request.design_spec
    assert isinstance(req_online_spec, OnlineFrequentistExperimentSpec)
    assert response.experiment_id is not None
    assert response.design_spec.arms[0].arm_id is not None
    assert response.design_spec.arms[1].arm_id is not None
    assert response.design_spec.experiment_name == req_online_spec.experiment_name
    assert response.design_spec.description == req_online_spec.description
    assert response.design_spec.design_url is None
    assert response.design_spec.start_date == req_online_spec.start_date
    assert response.design_spec.end_date == req_online_spec.end_date
    assert isinstance(response.design_spec, OnlineFrequentistExperimentSpec)
    assert response.design_spec.table_name == req_online_spec.table_name
    assert response.design_spec.primary_key == req_online_spec.primary_key
    assert response.design_spec.strata == [Stratum(field_name="gender")]
    # Online experiments don't have power analyses by default
    assert response.power_analyses is None

    # Verify assign_summary for online experiment
    assert response.assign_summary is not None
    assert response.assign_summary.sample_size == 0
    assert response.assign_summary.balance_check is None
    assert response.assign_summary.arm_sizes is not None
    assert all(arm_size.size == 0 for arm_size in response.assign_summary.arm_sizes)

    # Verify database state
    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    assert experiment.experiment_type == ExperimentsType.FREQ_ONLINE
    assert experiment.datasource_table == req_online_spec.table_name
    assert experiment.name == req_online_spec.experiment_name
    assert experiment.description == req_online_spec.description
    assert experiment.design_url == ""
    # Online experiments still go through a review step before being committed
    assert experiment.state == ExperimentState.ASSIGNED
    assert experiment.datasource_id == testing_datasource.datasource_id
    assert_dates_equal(experiment.start_date, req_online_spec.start_date)
    assert_dates_equal(experiment.end_date, req_online_spec.end_date)
    # Verify stats parameters were stored correctly
    assert experiment.power == req_online_spec.power
    assert experiment.alpha == req_online_spec.alpha
    assert experiment.fstat_thresh == req_online_spec.fstat_thresh
    assert experiment.desired_n == req_online_spec.desired_n
    # Verify design_spec was stored correctly
    converter = ExperimentStorageConverter(experiment)
    assert converter.get_design_spec() == response.design_spec
    assert experiment.balance_check is None
    balance_check_is_sql_null = xngin_session.scalar(
        select(tables.Experiment.balance_check.is_(None)).where(tables.Experiment.id == experiment.id)
    )
    assert balance_check_is_sql_null is True
    # Verify no power_analyses for online experiments
    assert experiment.power_analyses is None
    power_analyses_is_sql_null = xngin_session.scalar(
        select(tables.Experiment.power_analyses.is_(None)).where(tables.Experiment.id == experiment.id)
    )
    assert power_analyses_is_sql_null is True

    # Verify arms were created in database
    arms = (xngin_session.scalars(select(tables.Arm).where(tables.Arm.experiment_id == experiment.id))).all()
    assert len(arms) == 2
    arm_ids = {arm.id for arm in arms}
    expected_arm_ids = {arm.arm_id for arm in response.design_spec.arms}
    assert arm_ids == expected_arm_ids
    # Verify arm positions were stored correctly
    for i, (req_arm, db_arm) in enumerate(zip(req_online_spec.arms, arms, strict=True), start=1):
        assert db_arm.position == i
        assert req_arm.arm_name == db_arm.name
        assert req_arm.arm_weight is None

    # Verify that no assignments were created for online experiment
    assignments = (
        xngin_session.scalars(select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment.id))
    ).all()
    assert len(assignments) == 0


@pytest.mark.parametrize("reorder_arms", [True, False])
def test_create_experiment_impl_for_mab_online(xngin_session, testing_datasource, reorder_arms: bool):
    """Test implementation of creating an online experiment."""
    request = make_create_online_bandit_experiment_request()
    response = create_bandit_online_experiment_impl(
        request=request.model_copy(deep=True),
        xngin_session=xngin_session,
        organization_id=testing_datasource.organization_id,
        datasource_id=testing_datasource.datasource_id,
        validated_webhooks=[],
    )
    # Verify response
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED

    # Verify design_spec
    assert response.experiment_id is not None
    assert response.design_spec.arms[0].arm_id is not None
    assert response.design_spec.arms[1].arm_id is not None
    assert response.design_spec.experiment_name == request.design_spec.experiment_name
    assert response.design_spec.description == request.design_spec.description
    assert response.design_spec.start_date == request.design_spec.start_date
    assert response.design_spec.end_date == request.design_spec.end_date
    assert isinstance(response.design_spec, MABExperimentSpec)

    # Verify assign_summary for online experiment
    assert response.assign_summary is not None
    assert response.assign_summary.sample_size == 0
    assert response.assign_summary.balance_check is None
    assert response.assign_summary.arm_sizes is not None
    assert all(arm_size.size == 0 for arm_size in response.assign_summary.arm_sizes)

    # Verify database state
    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    assert experiment is not None
    if reorder_arms:
        experiment.arms.append(experiment.arms.pop(0))
        xngin_session.commit()
        xngin_session.refresh(experiment)

    assert experiment.experiment_type == ExperimentsType.MAB_ONLINE
    assert experiment.datasource_table is None
    assert experiment.name == request.design_spec.experiment_name
    assert experiment.description == request.design_spec.description
    # Online experiments still go through a review step before being committed
    assert experiment.state == ExperimentState.ASSIGNED
    assert experiment.datasource_id == testing_datasource.datasource_id
    assert_dates_equal(experiment.start_date, request.design_spec.start_date)
    assert_dates_equal(experiment.end_date, request.design_spec.end_date)

    # Verify design_spec was stored correctly
    converter = ExperimentStorageConverter(experiment)
    converted_design_spec = converter.get_design_spec()
    assert converted_design_spec == response.design_spec
    assert isinstance(converted_design_spec, MABExperimentSpec)
    for arms in converted_design_spec.arms:
        if response.design_spec.prior_type == PriorTypes.NORMAL:
            assert arms.mu is not None
            assert arms.covariance is not None
        elif response.design_spec.prior_type == PriorTypes.BETA:
            assert arms.alpha is not None
            assert arms.beta is not None

    # Verify arms were created in database
    arms = (xngin_session.scalars(select(tables.Arm).where(tables.Arm.experiment_id == experiment.id))).all()
    assert len(arms) == 2
    arm_ids = {arm.id for arm in arms}
    expected_arm_ids = {arm.arm_id for arm in response.design_spec.arms}
    assert arm_ids == expected_arm_ids
    # Verify arm positions were stored correctly
    for i, (req_arm, db_arm) in enumerate(zip(request.design_spec.arms, arms, strict=True), start=1):
        assert db_arm.position == i
        assert req_arm.arm_name == db_arm.name
        assert req_arm.arm_weight is None

    # Verify that no assignments were created for online experiment
    assignments = (xngin_session.scalars(select(tables.Draw).where(tables.Draw.experiment_id == experiment.id))).all()
    assert len(assignments) == 0


def test_create_experiment_impl_for_cmab_online(xngin_session, testing_datasource):
    """Test implementation of creating an online experiment."""
    request = make_create_online_bandit_experiment_request(experiment_type=ExperimentsType.CMAB_ONLINE)

    response = create_bandit_online_experiment_impl(
        request=request.model_copy(deep=True),
        xngin_session=xngin_session,
        organization_id=testing_datasource.organization_id,
        datasource_id=testing_datasource.datasource_id,
        validated_webhooks=[],
    )
    # Verify response
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED

    # Verify design_spec
    assert isinstance(response.design_spec, CMABExperimentSpec)
    assert response.experiment_id is not None
    assert response.design_spec.arms[0].arm_id is not None
    assert response.design_spec.arms[1].arm_id is not None
    assert response.design_spec.contexts is not None
    assert len(response.design_spec.contexts) == 2
    assert response.design_spec.contexts[0].context_id is not None
    assert response.design_spec.contexts[1].context_id is not None
    assert response.design_spec.experiment_name == request.design_spec.experiment_name
    assert response.design_spec.description == request.design_spec.description
    assert response.design_spec.start_date == request.design_spec.start_date
    assert response.design_spec.end_date == request.design_spec.end_date

    # Verify assign_summary for online experiment
    assert response.assign_summary is not None
    assert response.assign_summary.sample_size == 0
    assert response.assign_summary.balance_check is None
    assert response.assign_summary.arm_sizes is not None
    assert all(arm_size.size == 0 for arm_size in response.assign_summary.arm_sizes)

    # Verify database state
    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    assert experiment.experiment_type == ExperimentsType.CMAB_ONLINE
    assert experiment.datasource_table is None
    assert experiment.name == request.design_spec.experiment_name
    assert experiment.description == request.design_spec.description
    # Online experiments still go through a review step before being committed
    assert experiment.state == ExperimentState.ASSIGNED
    assert experiment.datasource_id == testing_datasource.datasource_id
    assert_dates_equal(experiment.start_date, request.design_spec.start_date)
    assert_dates_equal(experiment.end_date, request.design_spec.end_date)

    # Verify design_spec was stored correctly
    converter = ExperimentStorageConverter(experiment)
    converted_design_spec = converter.get_design_spec()
    assert converted_design_spec == response.design_spec
    assert isinstance(converted_design_spec, CMABExperimentSpec)
    assert converted_design_spec.prior_type == PriorTypes.NORMAL
    for arms in converted_design_spec.arms:
        assert arms.mu is not None and len(arms.mu) == 2
        assert arms.covariance is not None and np.array(arms.covariance).size == 4

    assert converted_design_spec.contexts is not None
    for context in converted_design_spec.contexts:
        assert context.context_id is not None

    # Verify arms were created in database
    db_experiment = get_experiment_preloaded(xngin_session, response.experiment_id)

    db_arms = db_experiment.arms
    assert len(db_arms) == 2
    arm_ids = {arm.id for arm in db_arms}
    expected_arm_ids = {arm.arm_id for arm in response.design_spec.arms}
    assert arm_ids == expected_arm_ids
    # Verify arm positions were stored correctly
    for i, (req_arm, db_arm) in enumerate(zip(request.design_spec.arms, db_arms, strict=True), start=1):
        assert db_arm.position == i
        assert req_arm.arm_name == db_arm.name
        assert req_arm.arm_weight is None

    # Verify contexts were created in database
    contexts = db_experiment.contexts
    assert len(contexts) == 2
    context_ids = {context.id for context in contexts}
    expected_context_ids = {context.context_id for context in response.design_spec.contexts}
    assert context_ids == expected_context_ids

    # Verify that no assignments were created for online experiment
    assignments = (xngin_session.scalars(select(tables.Draw).where(tables.Draw.experiment_id == experiment.id))).all()
    assert len(assignments) == 0


@pytest.mark.parametrize(
    ("target_field_name", "expected_data_type"),
    [
        ("is_onboarded", "boolean"),
        ("current_income", "numeric"),
    ],
)
def test_create_experiment_impl_for_mab_dwh_online(
    xngin_session, testing_datasource, target_field_name: str, expected_data_type: str
):
    """MAB-DWH happy path: target column type is resolved from DWH and persisted on ExperimentField rows."""
    request = make_create_online_bandit_experiment_request(
        experiment_type=ExperimentsType.MAB_ONLINE_DWH,
        target_field_name=target_field_name,
        reward_type=LikelihoodTypes.BERNOULLI if expected_data_type == "boolean" else LikelihoodTypes.NORMAL,
    )

    response = create_experiment_impl(
        request=request.model_copy(deep=True),
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    assert isinstance(response.design_spec, MABDwhExperimentSpec)
    assert response.design_spec.target_field_name == target_field_name

    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    assert experiment.experiment_type == ExperimentsType.MAB_ONLINE_DWH
    assert experiment.datasource_table == TESTING_DWH_TABLE_NAME

    # Two ExperimentField rows: one is_unique_id, one is_target.
    experiment_fields = experiment.experiment_fields
    assert len(experiment_fields) == 2
    [unique_id_field] = [ef for ef in experiment_fields if ef.is_unique_id]
    [target_field] = [ef for ef in experiment_fields if ef.is_target]
    assert unique_id_field.field_name == "id"
    assert unique_id_field.data_type == "bigint"
    assert target_field.field_name == target_field_name
    assert target_field.data_type == expected_data_type
    assert not target_field.is_unique_id
    assert not unique_id_field.is_target


def test_create_experiment_impl_for_mab_dwh_missing_target_raises(xngin_session, testing_datasource):
    """MAB-DWH create with a target_field_name that doesn't exist in the DWH table fails loudly."""
    request = make_create_online_bandit_experiment_request(
        experiment_type=ExperimentsType.MAB_ONLINE_DWH,
        target_field_name="column_that_does_not_exist",
    )

    with pytest.raises(LateValidationError, match="column_that_does_not_exist"):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            random_state=42,
            validated_webhooks=[],
        )


@pytest.mark.parametrize(
    ("target_field_name", "reward_type"),
    [
        ("is_onboarded", LikelihoodTypes.NORMAL),
        ("current_income", LikelihoodTypes.BERNOULLI),
    ],
)
def test_create_experiment_impl_for_mab_dwh_incompatible_reward_type_raises(
    xngin_session, testing_datasource, target_field_name: str, reward_type: LikelihoodTypes
):
    """MAB-DWH create with a target_field_name that doesn't exist in the DWH table fails loudly."""
    request = make_create_online_bandit_experiment_request(
        experiment_type=ExperimentsType.MAB_ONLINE_DWH,
        target_field_name=target_field_name,
        reward_type=reward_type,
    )

    with pytest.raises(LateValidationError, match="only compatible with reward_type"):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            random_state=42,
            validated_webhooks=[],
        )


def test_create_experiment_impl_for_mab_dwh_unsupported_target_type_raises(xngin_session, testing_datasource):
    """MAB-DWH create with a non-bool/numeric target column fails at create-time."""
    request = make_create_online_bandit_experiment_request(
        experiment_type=ExperimentsType.MAB_ONLINE_DWH,
        target_field_name="gender",  # CHARACTER_VARYING — not supported as metric/target
    )

    with pytest.raises(LateValidationError, match="Only boolean or numeric data types are supported as targets"):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            random_state=42,
            validated_webhooks=[],
        )


@pytest.mark.parametrize(
    ("experiment_type", "reward_type", "prior_type"),
    [
        (ExperimentsType.MAB_ONLINE, LikelihoodTypes.NORMAL, PriorTypes.NORMAL),
        (ExperimentsType.MAB_ONLINE, LikelihoodTypes.BERNOULLI, PriorTypes.BETA),
        (ExperimentsType.CMAB_ONLINE, LikelihoodTypes.NORMAL, PriorTypes.NORMAL),
    ],
)
def test_create_experiment_impl_for_bandit_with_arm_weights(
    xngin_session, testing_datasource, experiment_type, reward_type, prior_type
):
    """Test implementation of creating an online experiment."""
    request = make_create_online_bandit_experiment_request(
        experiment_type=experiment_type, reward_type=reward_type, prior_type=prior_type
    )
    for i, arm in enumerate(request.design_spec.arms):
        assert isinstance(arm, ArmBandit)
        arm.arm_weight = 100 * (i + 1) / (len(request.design_spec.arms) + 1)
        arm.mu_init = None
        arm.sigma_init = None
        arm.alpha_init = None
        arm.beta_init = None

    response = create_bandit_online_experiment_impl(
        request=request.model_copy(deep=True),
        xngin_session=xngin_session,
        organization_id=testing_datasource.organization_id,
        datasource_id=testing_datasource.datasource_id,
        validated_webhooks=[],
    )
    # Verify response
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED

    # Verify design_spec
    if experiment_type == ExperimentsType.MAB_ONLINE:
        assert isinstance(response.design_spec, MABExperimentSpec)
    else:
        assert isinstance(response.design_spec, CMABExperimentSpec)
    if experiment_type == ExperimentsType.CMAB_ONLINE:
        assert (
            response.design_spec.arms[0].mu_init is not None
            and response.design_spec.arms[0].mu is not None
            and len(response.design_spec.arms[0].mu) == 2
        )
        assert response.design_spec.arms[0].sigma_init is not None
        assert (
            response.design_spec.arms[0].covariance is not None
            and np.array(response.design_spec.arms[0].covariance).size == 4
        )
        assert (
            response.design_spec.arms[1].mu_init is not None
            and response.design_spec.arms[1].mu is not None
            and len(response.design_spec.arms[1].mu) == 2
        )
        assert response.design_spec.arms[1].sigma_init is not None
        assert (
            response.design_spec.arms[1].covariance is not None
            and np.array(response.design_spec.arms[1].covariance).size == 4
        )
    elif prior_type == PriorTypes.NORMAL:
        assert response.design_spec.arms[0].mu_init is not None and response.design_spec.arms[0].mu is not None
        assert (
            response.design_spec.arms[0].sigma_init is not None and response.design_spec.arms[0].covariance is not None
        )
        assert response.design_spec.arms[1].mu_init is not None and response.design_spec.arms[1].mu is not None
        assert (
            response.design_spec.arms[1].sigma_init is not None and response.design_spec.arms[1].covariance is not None
        )
    elif prior_type == PriorTypes.BETA:
        assert response.design_spec.arms[0].alpha_init is not None and response.design_spec.arms[0].alpha is not None
        assert response.design_spec.arms[0].beta_init is not None and response.design_spec.arms[0].beta is not None
        assert response.design_spec.arms[1].alpha_init is not None and response.design_spec.arms[1].alpha is not None
        assert response.design_spec.arms[1].beta_init is not None and response.design_spec.arms[1].beta is not None

    # Verify updated experiment state

    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    # Verify arm parameters were stored correctly
    for req_arm, db_arm in zip(response.design_spec.arms, experiment.arms, strict=True):
        assert req_arm.arm_weight == db_arm.arm_weight
        assert req_arm.mu_init == db_arm.mu_init
        assert req_arm.sigma_init == db_arm.sigma_init
        assert req_arm.alpha_init == db_arm.alpha_init
        assert req_arm.beta_init == db_arm.beta_init
        assert req_arm.mu == db_arm.mu
        assert req_arm.covariance == db_arm.covariance
        assert req_arm.alpha == db_arm.alpha
        assert req_arm.beta == db_arm.beta


def test_create_experiment_impl_no_metric_stratification(
    xngin_session, testing_datasource, use_deterministic_participants
):
    """Test implementation of creating an experiment without stratifying on metrics."""
    participants = make_sample_data(n=100)
    request = make_create_preassigned_experiment_request(desired_n=len(participants))

    # Test with stratify_on_metrics=False
    response = create_experiment_impl(
        request=request.model_copy(deep=True),
        datasource=testing_datasource.ds,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        validated_webhooks=[],
    )

    # Verify basic response
    assert response.datasource_id == testing_datasource.datasource_id
    assert response.state == ExperimentState.ASSIGNED
    assert response.experiment_id.startswith("exp_")
    assert response.design_spec.arms[0].arm_id is not None
    # Same as in the stratify_on_metrics=True test.
    # Only the output assignments will also store a snapshot of the metric values as strata.
    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.strata == [Stratum(field_name="gender")]

    # Verify database state
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    # Verify assignments were created
    assignments = (
        xngin_session.scalars(select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment.id))
    ).all()
    assert len(assignments) == len(participants)
    # Check strata information only has gender, not is_onboarded
    sample_assignment = assignments[0]
    assert len(sample_assignment.strata) == 1
    assert sample_assignment.strata[0]["field_name"] == "gender"
    assert not any(s["field_name"] == "is_onboarded" for s in sample_assignment.strata)

    # Check for approximate balance in arm assignments
    arm1_id = response.design_spec.arms[0].arm_id
    arm2_id = response.design_spec.arms[1].arm_id
    num_control = sum(1 for a in assignments if a.arm_id == arm1_id)
    num_treat = sum(1 for a in assignments if a.arm_id == arm2_id)
    assert abs(num_control - num_treat) <= 1


def make_one_time_metric_request(*, desired_n: int, use_one_time_metric: bool) -> CreateExperimentRequest:
    """Preassigned request whose eligible pool is 100 rows with a null primary metric and 100 rows without.

    In the testing DWH, is_onboarded_onetime is NULL for ids 1-500000 and set for ids 500001-1000000, so
    filtering to ids around that boundary gives a pool that is half null, half non-null.
    """
    request_json = make_createexperimentrequest_json(
        experiment_type=ExperimentsType.FREQ_PREASSIGNED, desired_n=desired_n
    )
    request_json["design_spec"]["filters"] = [{"field_name": "id", "relation": "between", "value": [499_901, 500_100]}]
    request_json["design_spec"]["metrics"] = [
        {"field_name": "is_onboarded_onetime", "metric_pct_change": 0.1, "use_one_time_metric": use_one_time_metric}
    ]
    return CreateExperimentRequest.model_validate(request_json)


@pytest.mark.parametrize(
    ("use_one_time_metric", "desired_n", "expected_null_n", "expected_nonnull_n"),
    [
        (True, 100, 100, 0),  # One-time mode: only the 100 null rows in the pool are eligible.
        (False, 200, 100, 100),  # Default: the whole 200-row pool is eligible.
    ],
)
def test_create_preassigned_experiment_impl_one_time_metric_assigns_only_null_rows(
    xngin_session, testing_datasource, use_one_time_metric, desired_n, expected_null_n, expected_nonnull_n
):
    # Deliberately not using use_deterministic_participants: it orders by id, and the lowest ids in the pool are the
    # null ones, so a broken null filter would still pick only null rows. With real random sampling, a broken
    # filter picks non-null rows from the mixed pool with near certainty.
    request = make_one_time_metric_request(desired_n=desired_n, use_one_time_metric=use_one_time_metric)

    response = create_experiment_impl(
        request=request,
        datasource=testing_datasource.ds,
        random_state=42,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        validated_webhooks=[],
    )

    assignments = xngin_session.scalars(
        select(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == response.experiment_id)
    ).all()
    participant_ids = [int(a.participant_id) for a in assignments]
    assert sum(pid <= 500_000 for pid in participant_ids) == expected_null_n
    assert sum(pid > 500_000 for pid in participant_ids) == expected_nonnull_n

    # The toggle is persisted, so the create response and a later read both report how the experiment was created.
    assert isinstance(response.design_spec, PreassignedFrequentistExperimentSpec)
    assert response.design_spec.metrics[0].use_one_time_metric == use_one_time_metric
    experiment = get_experiment_preloaded(xngin_session, response.experiment_id)
    rehydrated_design_spec = ExperimentStorageConverter(experiment).get_design_spec()
    assert isinstance(rehydrated_design_spec, PreassignedFrequentistExperimentSpec)
    assert rehydrated_design_spec.metrics[0].use_one_time_metric == use_one_time_metric


def test_get_design_spec_metrics_puts_one_time_primary_metric_first():
    # experiment_fields has no defined order. If the primary metric came back second, the "one-time mode only on
    # the primary metric" validator would reject the stored experiment's own design spec.
    experiment = tables.Experiment(
        experiment_fields=[
            tables.ExperimentField(
                field_name="secondary",
                data_type="boolean",
                is_primary_metric=False,
                metric_pct_change=0.1,
                use_one_time_metric=False,
            ),
            tables.ExperimentField(
                field_name="primary",
                data_type="boolean",
                is_primary_metric=True,
                metric_pct_change=0.1,
                use_one_time_metric=True,
            ),
        ]
    )

    metrics = ExperimentStorageConverter(experiment).get_design_spec_metrics()

    assert [m.field_name for m in metrics] == ["primary", "secondary"]
    assert [m.use_one_time_metric for m in metrics] == [True, False]


def test_create_preassigned_experiment_impl_one_time_metric_rejects_too_few_null_rows(
    xngin_session, testing_datasource
):
    # Only 100 null rows are eligible, but 200 are requested.
    request = make_one_time_metric_request(desired_n=200, use_one_time_metric=True)

    with pytest.raises(
        LateValidationError,
        match=(
            r'only 100 participants have no value for "is_onboarded_onetime", '
            r"fewer than the desired sample size of 200\. Turn off one-time mode"
        ),
    ):
        create_experiment_impl(
            request=request,
            datasource=testing_datasource.ds,
            random_state=42,
            xngin_session=xngin_session,
            stratify_on_metrics=False,
            validated_webhooks=[],
        )

    # Nothing is persisted when creation is blocked.
    assert xngin_session.scalars(select(tables.Experiment)).all() == []


def test_get_experiment_impl_of_legacy_experiment(xngin_session, testing_datasource):
    """Basic test for get_experiment_impl returning expected properties."""
    # Insert a committed experiment and get its ID.
    experiment_db, expected_design_spec = make_insertable_experiment(
        testing_datasource.ds,
        ExperimentState.COMMITTED,
        table_name=TESTING_DWH_TABLE_NAME,
        primary_key="id",
    )
    experiment_db.webhooks = [
        tables.Webhook(
            id="wh1",
            name="wh",
            type="experiment.created",
            url="https://url",
            organization_id=testing_datasource.organization_id,
        )
    ]
    xngin_session.add(experiment_db)
    xngin_session.commit()

    experiment_db = get_experiment_preloaded(xngin_session, experiment_db.id)
    result: GetExperimentResponse = get_experiment_impl(experiment_db)

    # Simple field presence checks
    assert result.experiment_id == experiment_db.id
    assert result.datasource_id == testing_datasource.datasource_id
    assert result.state == ExperimentState.COMMITTED
    assert result.power_analyses is None
    assert result.assign_summary is not None
    assert result.webhooks == ["wh1"]
    diff = DeepDiff(result.design_spec, expected_design_spec, exclude_regex_paths=[r"arms\[\d+\].arm_id"])
    assert not diff, f"Objects differ:\n{diff.pretty()}"


def make_experiment_with_assignments(
    xngin_session,
    datasource: tables.Datasource,
    experiment: tables.Experiment | None = None,
) -> tables.Experiment:
    """Helper test function that commits a new preassigned experiment with assignments."""
    if experiment is None:
        experiment = insert_experiment_and_arms(xngin_session, datasource)
    else:
        # Ensure the experiment has an id.
        xngin_session.add(experiment)
        xngin_session.flush()

    arm1_id = experiment.arms[0].id
    arm2_id = experiment.arms[1].id

    assignments: list[tables.ArmAssignment] | list[tables.Draw]

    match experiment.experiment_type:
        case ExperimentsType.FREQ_PREASSIGNED.value | ExperimentsType.FREQ_ONLINE.value:
            arm1_id = experiment.arms[0].id
            arm2_id = experiment.arms[1].id
            assignments = [
                tables.ArmAssignment(
                    experiment_id=experiment.id,
                    participant_id="p1",
                    arm_id=arm1_id,
                    created_at=datetime(2025, 1, 1, tzinfo=UTC),
                    strata=[
                        {"field_name": "gender", "strata_value": "F"},
                        {"field_name": "ethnicity", "strata_value": "Asian"},
                    ],
                ),
                tables.ArmAssignment(
                    experiment_id=experiment.id,
                    participant_id="p2",
                    arm_id=arm2_id,
                    created_at=datetime(2025, 1, 2, tzinfo=UTC),
                    strata=[
                        {"field_name": "gender", "strata_value": "M"},
                        {"field_name": "ethnicity", "strata_value": "esc,aped"},
                    ],
                ),
            ]
        case ExperimentsType.MAB_ONLINE.value:
            assignments = [
                tables.Draw(
                    experiment_id=experiment.id,
                    participant_id="p1",
                    arm_id=arm1_id,
                    created_at=datetime(2025, 1, 1, tzinfo=UTC),
                    outcome=0.0,
                    autofailed_outcome=False,
                ),
                tables.Draw(
                    experiment_id=experiment.id,
                    participant_id="p2",
                    arm_id=arm2_id,
                    created_at=datetime(2025, 1, 2, tzinfo=UTC),
                    outcome=1.0,
                    autofailed_outcome=False,
                ),
            ]
        case ExperimentsType.CMAB_ONLINE.value:
            assignments = [
                tables.Draw(
                    experiment_id=experiment.id,
                    participant_id="p1",
                    arm_id=arm1_id,
                    created_at=datetime(2025, 1, 1, tzinfo=UTC),
                    observed_at=datetime(2025, 1, 3, tzinfo=UTC),
                    context_vals=[0.0, 0.0],
                    outcome=0.0,
                    autofailed_outcome=False,
                ),
                tables.Draw(
                    experiment_id=experiment.id,
                    participant_id="p2",
                    arm_id=arm2_id,
                    created_at=datetime(2025, 1, 2, tzinfo=UTC),
                    observed_at=datetime(2025, 1, 4, tzinfo=UTC),
                    context_vals=[1.0, 1.0],
                    outcome=1.0,
                    autofailed_outcome=False,
                ),
            ]
        case _:
            raise ValueError(f"Unsupported experiment type: {experiment.experiment_type}")

    xngin_session.add_all(assignments)
    xngin_session.add_all([
        tables.ArmStats(arm_id=arm1_id, population=1),
        tables.ArmStats(arm_id=arm2_id, population=1),
    ])
    xngin_session.commit()

    return experiment


async def collect_streaming_response_body(response) -> bytes:
    return b"".join([chunk async for chunk in response.body_iterator])


async def test_get_experiment_assignments_as_csv_impl(xngin_session, testing_datasource):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=PreassignedFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[Stratum(field_name="ethnicity"), Stratum(field_name="gender")],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[],
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)
    xngin_session.refresh(experiment, ["arms"])

    arm_name_to_id = {a.name: a.id for a in experiment.arms}
    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    assert b"\r" not in csv_bytes
    assert csv_bytes.count(b"\n") == 3
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at,ethnicity,gender"
    assert set(rows[1:]) == {
        f"p1,{arm_name_to_id['control']},control,2025-01-01T00:00:00Z,Asian,F",
        f'p2,{arm_name_to_id["treatment"]},treatment,2025-01-02T00:00:00Z,"esc,aped",M',
    }


async def test_get_experiment_assignments_as_csv_impl_emits_null_for_missing_metadata_strata(
    xngin_session, testing_datasource
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=PreassignedFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[Stratum(field_name="current_income"), Stratum(field_name="gender")],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[],
        ),
    )
    # These arm assignments are missing the strata "current_income"
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)

    arm_name_to_id = {a.name: a.id for a in experiment.arms}
    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    assert b"\r" not in csv_bytes
    assert csv_bytes.count(b"\n") == 3
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at,current_income,gender"
    assert set(rows[1:]) == {
        f"p1,{arm_name_to_id['control']},control,2025-01-01T00:00:00Z,,F",
        f"p2,{arm_name_to_id['treatment']},treatment,2025-01-02T00:00:00Z,,M",
    }


async def test_get_experiment_assignments_as_csv_impl_includes_header_for_empty_export(
    xngin_session, testing_datasource
):
    experiment = insert_experiment_and_arms(xngin_session, testing_datasource.ds)
    xngin_session.refresh(experiment, ["arms"])

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    assert b"\r" not in csv_bytes
    assert csv_bytes.count(b"\n") == 1
    rows = csv_bytes.decode().splitlines()
    assert rows == ["participant_id,arm_id,arm_name,created_at,gender"]


async def test_get_experiment_assignments_as_csv_impl_uses_sorted_strata_header_order(
    xngin_session, testing_datasource
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=PreassignedFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[Stratum(field_name="gender"), Stratum(field_name="current_income")],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[],
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at,current_income,gender"


async def test_get_experiment_assignments_as_csv_impl_omits_strata_columns_when_none_defined(
    xngin_session, testing_datasource
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=PreassignedFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[],
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)
    arm_name_to_id = {a.name: a.id for a in experiment.arms}

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    assert b"\r" not in csv_bytes
    assert csv_bytes.count(b"\n") == 3
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at"
    assert set(rows[1:]) == {
        f"p1,{arm_name_to_id['control']},control,2025-01-01T00:00:00Z",
        f"p2,{arm_name_to_id['treatment']},treatment,2025-01-02T00:00:00Z",
    }


FREQ_CSV_COLUMNS = ["participant_id", "arm_id", "arm_name", "created_at"]
# Distinct names that Postgres would truncate to the same 63-byte identifier.
LONG_STRATUM_A = "x" * 63 + "_a"
LONG_STRATUM_B = "x" * 63 + "_b"


def make_experiment_with_renamed_strata(
    xngin_session: Session,
    datasource: tables.Datasource,
    strata_names: list[str],
) -> tables.Experiment:
    """Commits a preassigned experiment with strata named strata_names and one assignment, for participant p1.

    The test warehouse can't hold every name as a column, so up to 3 stand-in strata are designed, then renamed.
    p1's value for each stratum is its index in strata_names.
    """
    stand_ins = ["current_income", "ethnicity", "gender"][: len(strata_names)]
    assert len(stand_ins) == len(strata_names)
    experiment, _ = make_insertable_experiment(
        datasource,
        design_spec=PreassignedFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[Stratum(field_name=name) for name in stand_ins],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[],
        ),
    )
    strata_fields = sorted((f for f in experiment.experiment_fields if f.is_strata), key=lambda f: f.field_name)
    for field, name in zip(strata_fields, strata_names, strict=True):
        field.field_name = name
    xngin_session.add(experiment)
    xngin_session.flush()
    xngin_session.add(
        tables.ArmAssignment(
            experiment_id=experiment.id,
            participant_id="p1",
            arm_id=experiment.arms[0].id,
            created_at=datetime(2025, 1, 1, tzinfo=UTC),
            strata=[{"field_name": name, "strata_value": str(i)} for i, name in enumerate(strata_names)],
        )
    )
    xngin_session.commit()
    return experiment


async def export_assignments_csv(xngin_session: Session, experiment: tables.Experiment) -> list[list[str]]:
    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    return list(csv.reader(StringIO((await collect_streaming_response_body(response)).decode())))


async def test_get_experiment_assignments_as_csv_impl_keeps_long_strata_names_that_share_a_prefix(
    xngin_session, testing_datasource
):
    experiment = make_experiment_with_renamed_strata(
        xngin_session, testing_datasource.ds, [LONG_STRATUM_A, LONG_STRATUM_B]
    )

    header, row = await export_assignments_csv(xngin_session, experiment)

    assert header == [*FREQ_CSV_COLUMNS, LONG_STRATUM_A, LONG_STRATUM_B]
    assert row[-2:] == ["0", "1"]


@pytest.mark.parametrize(
    "stratum_name",
    [
        pytest.param("y" * 100, id="ascii"),
        # 40 characters but 80 bytes: Postgres limits identifiers by bytes.
        pytest.param("é" * 40, id="multibyte"),
        # The longest name experiment_fields.field_name can store.
        pytest.param("z" * 255, id="longest"),
    ],
)
async def test_get_experiment_assignments_as_csv_impl_keeps_full_name_of_long_stratum(
    xngin_session, testing_datasource, stratum_name
):
    experiment = make_experiment_with_renamed_strata(xngin_session, testing_datasource.ds, [stratum_name])

    header, row = await export_assignments_csv(xngin_session, experiment)

    assert header == [*FREQ_CSV_COLUMNS, stratum_name]
    assert row[-1] == "0"


@pytest.mark.parametrize("stratum_name", FREQ_CSV_COLUMNS)
async def test_get_experiment_assignments_as_csv_impl_prefixes_strata_named_like_columns(
    xngin_session, testing_datasource, stratum_name
):
    experiment = make_experiment_with_renamed_strata(xngin_session, testing_datasource.ds, [stratum_name])

    header, row = await export_assignments_csv(xngin_session, experiment)

    assert header == [*FREQ_CSV_COLUMNS, f"strata_{stratum_name}"]
    assert row[-1] == "0"


async def test_get_experiment_assignments_as_csv_impl_suffixes_prefixed_header_that_a_stratum_has(
    xngin_session, testing_datasource
):
    experiment = make_experiment_with_renamed_strata(
        xngin_session, testing_datasource.ds, ["participant_id", "strata_participant_id"]
    )

    header, row = await export_assignments_csv(xngin_session, experiment)

    assert header == [*FREQ_CSV_COLUMNS, "strata_participant_id_1", "strata_participant_id"]
    assert row[-2:] == ["0", "1"]


async def test_get_experiment_assignments_as_csv_impl_keeps_stratum_named_cluster_key_without_a_cluster_key(
    xngin_session, testing_datasource
):
    experiment = make_experiment_with_renamed_strata(xngin_session, testing_datasource.ds, ["cluster_key"])

    header, _ = await export_assignments_csv(xngin_session, experiment)

    assert header == [*FREQ_CSV_COLUMNS, "cluster_key"]


async def test_get_experiment_assignments_as_csv_impl_quotes_strata_headers(xngin_session, testing_datasource):
    experiment = make_experiment_with_renamed_strata(xngin_session, testing_datasource.ds, ["has,comma", 'quo"te'])

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)

    assert csv_bytes.decode().splitlines()[0] == 'participant_id,arm_id,arm_name,created_at,"has,comma","quo""te"'


def test_get_experiment_assignments_impl_keeps_long_strata_names_that_share_a_prefix(xngin_session, testing_datasource):
    experiment = make_experiment_with_renamed_strata(
        xngin_session, testing_datasource.ds, [LONG_STRATUM_A, LONG_STRATUM_B]
    )

    [assignment] = get_experiment_assignments_impl(xngin_session, experiment)

    assert assignment["strata"] == [
        {"field_name": LONG_STRATUM_A, "strata_value": "0"},
        {"field_name": LONG_STRATUM_B, "strata_value": "1"},
    ]


async def test_get_experiment_assignments_as_csv_impl_omits_context_vals_for_mab_experiment(
    xngin_session, testing_datasource
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=MABExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[
                ArmBandit(arm_name="control", arm_description="", alpha_init=1, beta_init=1),
                ArmBandit(arm_name="treatment", arm_description="", alpha_init=1, beta_init=1),
            ],
            prior_type=PriorTypes.BETA,
            reward_type=LikelihoodTypes.BERNOULLI,
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)
    arm_name_to_id = {a.name: a.id for a in experiment.arms}

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at,outcome"
    assert set(rows[1:]) == {
        f"p1,{arm_name_to_id['control']},control,2025-01-01T00:00:00Z,0",
        f"p2,{arm_name_to_id['treatment']},treatment,2025-01-02T00:00:00Z,1",
    }


async def test_get_experiment_assignments_as_csv_impl_includes_context_vals_for_cmab_experiment(
    xngin_session, testing_datasource
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=CMABExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[
                ArmBandit(arm_name="control", arm_description="", mu_init=0, sigma_init=1),
                ArmBandit(arm_name="treatment", arm_description="", mu_init=0, sigma_init=1),
            ],
            contexts=[
                Context(context_name="context1", context_description="", value_type=ContextType.BINARY),
                Context(context_name="context2", context_description="", value_type=ContextType.REAL_VALUED),
            ],
            prior_type=PriorTypes.NORMAL,
            reward_type=LikelihoodTypes.BERNOULLI,
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)
    arm_name_to_id = {a.name: a.id for a in experiment.arms}

    response = get_experiment_assignments_as_csv_impl(xngin_session, experiment)
    csv_bytes = await collect_streaming_response_body(response)
    rows = csv_bytes.decode().splitlines()
    assert rows[0] == "participant_id,arm_id,arm_name,created_at,outcome,context_vals"
    assert set(rows[1:]) == {
        f'p1,{arm_name_to_id["control"]},control,2025-01-01T00:00:00Z,0,"{{0,0}}"',
        f'p2,{arm_name_to_id["treatment"]},treatment,2025-01-02T00:00:00Z,1,"{{1,1}}"',
    }


def test_get_existing_assignment_for_participant(xngin_session, testing_datasource):
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds)
    xngin_session.refresh(experiment, ["arm_assignments"])
    expected_assignment = experiment.arm_assignments[0]

    assignment = get_existing_assignment_for_participant(
        xngin_session,
        experiment.id,
        expected_assignment.participant_id,
        experiment.experiment_type,
    )
    assert assignment is not None
    assert assignment.participant_id == expected_assignment.participant_id
    assert str(assignment.arm_id) == expected_assignment.arm_id

    assignment = get_existing_assignment_for_participant(
        xngin_session, experiment.id, "new_id", experiment.experiment_type
    )
    assert assignment is None


def test_create_assignment_for_participant_errors(xngin_session, testing_datasource):
    # Test assignment while in an experiment state not valid for assignments.
    # Preassigned will short circuit before the invalid state check so will NOT raise.
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        ExperimentState.ASSIGNED,
        experiment_type=ExperimentsType.FREQ_PREASSIGNED,
    )
    experiment.arms = []
    response = create_assignment_for_participant(xngin_session, experiment, "p1", None, random_state=66)
    assert response is None

    # But an online experiment in this invalid state will raise.
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        ExperimentState.ASSIGNED,
        experiment_type=ExperimentsType.FREQ_ONLINE,
    )
    with pytest.raises(ExperimentsAssignmentError, match="Invalid experiment state: assigned"):
        create_assignment_for_participant(xngin_session, experiment, "p1", None, random_state=66)

    # Test that an online experiment with no arms will raise.
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        ExperimentState.COMMITTED,
        experiment_type=ExperimentsType.FREQ_ONLINE,
    )
    experiment.arms = []
    with pytest.raises(ExperimentsAssignmentError, match="Experiment has no arms"):
        create_assignment_for_participant(xngin_session, experiment, "p1", None, random_state=66)


def test_create_assignment_rejects_preassigned_even_without_stopped_at(xngin_session, testing_datasource):
    """Preassigned experiments must never accept new assignments, even if stopped_assignments_at is somehow None."""
    experiment = insert_experiment_and_arms(xngin_session, testing_datasource.ds)
    experiment.stopped_assignments_at = None
    xngin_session.commit()

    result = create_assignment_for_participant(xngin_session, experiment, "new_id", None, random_state=66)
    assert result is None


def test_create_assignment_for_participant(xngin_session, testing_datasource):
    preassigned_experiment = insert_experiment_and_arms(xngin_session, testing_datasource.ds)
    # Assert that we won't create new assignments for preassigned experiments
    expect_none = create_assignment_for_participant(
        xngin_session, preassigned_experiment, "new_id", None, random_state=66
    )
    assert expect_none is None

    # Test create assignment for online frequentist and bandit experiments
    freq_online_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.FREQ_ONLINE,
    )
    assignment_freq_online = create_assignment_for_participant(
        xngin_session, freq_online_experiment, "new_id", random_state=66
    )

    mab_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
    )
    mab_assignment = create_assignment_for_participant(xngin_session, mab_experiment, "new_id", random_state=66)

    # For frequentist experiments
    # Assert that we do create new assignments for online experiments
    assert assignment_freq_online is not None
    assert assignment_freq_online.participant_id == "new_id"
    freq_online_arm_map = {arm.id: arm.name for arm in freq_online_experiment.arms}
    assert assignment_freq_online.arm_name == freq_online_arm_map[str(assignment_freq_online.arm_id)]
    assert not assignment_freq_online.strata

    # But that if we try to create an assignment for a participant that already has one, we get the existing one.
    assert create_assignment_for_participant(xngin_session, freq_online_experiment, "new_id") == assignment_freq_online

    # For MAB experiments
    # Assert that we do create new assignments for online MAB experiments
    assert mab_assignment is not None
    assert mab_assignment.participant_id == "new_id"

    mab_arm_map = {arm.id: arm.name for arm in mab_experiment.arms}
    assert mab_assignment.arm_name == mab_arm_map[str(mab_assignment.arm_id)]
    assert not mab_assignment.context_values
    assert mab_assignment.created_at is not None

    # But that if we try to create an assignment for a participant that already has one, we get the existing one.
    assert create_assignment_for_participant(xngin_session, mab_experiment, "new_id") == mab_assignment


def test_create_assignment_for_participant_with_unbalanced_arms(xngin_session, testing_datasource):
    """Test that online experiments respect arm_weights for unbalanced allocation."""
    request = make_createexperimentrequest_json(experiment_type=ExperimentsType.FREQ_ONLINE)
    expected_weights = [80.0, 20.0]
    request["design_spec"]["arms"][0]["arm_weight"] = expected_weights[0]
    request["design_spec"]["arms"][1]["arm_weight"] = expected_weights[1]

    response = create_experiment_impl(
        request=CreateExperimentRequest.model_validate(request),
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    # Commit the experiment so we can create assignments
    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    commit_experiment_impl(xngin_session, experiment)
    xngin_session.refresh(experiment, ["arms"])

    # Create many assignments to check the distribution
    n_assignments = 100
    arm_counts = {arm.arm_id: 0 for arm in response.design_spec.arms}
    for i in range(n_assignments):
        assignment = create_assignment_for_participant(xngin_session, experiment, f"participant_{i}", random_state=i)
        assert assignment is not None
        arm_counts[assignment.arm_id] += 1

    # Check allocation distribution
    total = sum(arm_counts.values())
    proportions = {arm_id: count / total for arm_id, count in arm_counts.items()}
    # Find the control and treatment arms
    control_arm_id = next(arm.arm_id for arm in response.design_spec.arms if arm.arm_name == "control")
    treatment_arm_id = next(arm.arm_id for arm in response.design_spec.arms if arm.arm_name == "treatment")
    assert proportions[control_arm_id] == pytest.approx(expected_weights[0] / 100, abs=0.05)
    assert proportions[treatment_arm_id] == pytest.approx(expected_weights[1] / 100, abs=0.05)


def test_create_assignment_for_participant_with_three_weighted_arms(xngin_session, testing_datasource):
    """Test that online experiments respect arm_weights for three weighted arms."""
    request = make_createexperimentrequest_json(experiment_type=ExperimentsType.FREQ_ONLINE)
    request["design_spec"]["arms"].append({"arm_name": "T2", "arm_description": "treatment2"})
    expected_weights = [33.3, 33.4, 33.3]
    request["design_spec"]["arms"][0]["arm_weight"] = expected_weights[0]
    request["design_spec"]["arms"][1]["arm_weight"] = expected_weights[1]
    request["design_spec"]["arms"][2]["arm_weight"] = expected_weights[2]

    response = create_experiment_impl(
        request=CreateExperimentRequest.model_validate(request),
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )

    # Commit the experiment so we can create assignments
    experiment = xngin_session.get(tables.Experiment, response.experiment_id)
    commit_experiment_impl(xngin_session, experiment)
    xngin_session.refresh(experiment, ["arms"])

    # Create many assignments to check the distribution
    n_assignments = 200
    arm_counts = {arm.arm_id: 0 for arm in response.design_spec.arms}
    for i in range(n_assignments):
        assignment = create_assignment_for_participant(xngin_session, experiment, f"participant_{i}", random_state=i)
        assert assignment is not None
        arm_counts[assignment.arm_id] += 1

    # Check allocation distribution
    total = sum(arm_counts.values())
    proportions = [count / total for count in arm_counts.values()]
    assert proportions[0] == pytest.approx(expected_weights[0] / 100, abs=0.1)
    assert proportions[1] == pytest.approx(expected_weights[1] / 100, abs=0.1)
    assert proportions[2] == pytest.approx(expected_weights[2] / 100, abs=0.1)


@pytest.mark.parametrize(
    ("experiment_type", "stopped_reason"),
    [
        (ExperimentsType.FREQ_PREASSIGNED, StopAssignmentReason.PREASSIGNED),
        (ExperimentsType.FREQ_ONLINE, StopAssignmentReason.END_DATE),
        (ExperimentsType.MAB_ONLINE, StopAssignmentReason.END_DATE),
        (ExperimentsType.CMAB_ONLINE, StopAssignmentReason.END_DATE),
    ],
)
def test_create_assignment_for_participant_stopped_reason(
    xngin_session, testing_datasource, experiment_type, stopped_reason
):
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=experiment_type,
        end_date=datetime.now(UTC) - timedelta(days=1),
    )

    # Assert that we don't create assignments for experiments in the past,
    # but for preassigned experiments we don't set a stopped_reason.
    assignment = create_assignment_for_participant(
        xngin_session,
        experiment,
        "new_id",
        [1.0, 1.0] if experiment_type == ExperimentsType.CMAB_ONLINE else None,
        random_state=66,
    )
    assert assignment is None
    assert experiment.stopped_assignments_reason == stopped_reason
    if stopped_reason is not None:
        assert experiment.stopped_assignments_at is not None
        assert datetime.now(UTC) - experiment.stopped_assignments_at < timedelta(seconds=1)
    else:
        assert experiment.stopped_assignments_at is None


@pytest.mark.parametrize(
    "experiment_type",
    [ExperimentsType.FREQ_ONLINE, ExperimentsType.MAB_ONLINE, ExperimentsType.CMAB_ONLINE],
)
def test_create_assignment_for_participant_returns_assignment_created_concurrently(
    xngin_session, testing_datasource, experiment_type, mocker
):
    """A request that loses the race to assign a participant returns the winner's assignment instead of failing."""
    experiment = insert_experiment_and_arms(xngin_session, testing_datasource.ds, experiment_type=experiment_type)
    context_vals = [1.0, 1.0] if experiment_type == ExperimentsType.CMAB_ONLINE else None
    winner_arm, loser_arm = sorted(experiment.arms, key=lambda a: a.name)[:2]

    # Another request assigns the participant and commits after this request found no existing assignment.
    table = tables.ArmAssignment if experiment_type == ExperimentsType.FREQ_ONLINE else tables.Draw
    extra = {"strata": []} if table is tables.ArmAssignment else {"context_vals": context_vals}
    with database.get_engine().begin() as conn:
        winner_created_at = conn.execute(
            insert(table)
            .values(experiment_id=experiment.id, participant_id="p1", arm_id=winner_arm.id, **extra)
            .returning(table.created_at)
        ).scalar_one()
        conn.execute(insert(tables.ArmStats).values(arm_id=winner_arm.id, population=1))

    mocker.patch.object(experiments_common, "choose_online_arm", return_value=loser_arm)
    mocker.patch.object(experiments_common, "choose_bandit_arm", return_value=loser_arm)
    assignment = create_assignment_for_participant(xngin_session, experiment, "p1", context_vals)

    assert assignment is not None
    assert assignment.arm_id == winner_arm.id
    assert assignment.arm_name == winner_arm.name
    assert assignment.created_at == winner_created_at
    populations = dict(
        xngin_session.execute(
            select(tables.ArmStats.arm_id, tables.ArmStats.population).where(
                tables.ArmStats.arm_id.in_([arm.id for arm in experiment.arms])
            )
        ).all()
    )
    assert populations.get(winner_arm.id) == 1
    assert loser_arm.id not in populations


def test_create_assignment_for_participant_does_not_stop_an_experiment_extended_concurrently(
    xngin_session, testing_datasource
):
    """A request that loaded the experiment before its end date was extended must not record an end date stop."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.FREQ_ONLINE,
        end_date=datetime.now(UTC) - timedelta(days=1),
    )
    # Another request extends the end date and commits, while this session still holds the old end date.
    with database.get_engine().begin() as conn:
        conn.execute(
            update(tables.Experiment)
            .where(tables.Experiment.id == experiment.id)
            .values(end_date=datetime.now(UTC) + timedelta(days=7))
        )

    assert create_assignment_for_participant(xngin_session, experiment, "new_id", random_state=66) is None

    xngin_session.refresh(experiment)
    assert experiment.stopped_assignments_at is None
    assert experiment.stopped_assignments_reason is None


def test_update_experiment_clears_an_end_date_stop_recorded_concurrently(xngin_session, testing_datasource):
    """Extending the end date clears an end date stop committed after the update request loaded the experiment."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.FREQ_ONLINE,
        end_date=datetime.now(UTC) - timedelta(days=1),
    )
    assert experiment.stopped_assignments_at is None
    # An assignment request records the end date stop and commits, while this session still sees no stop.
    with database.get_engine().begin() as conn:
        conn.execute(
            update(tables.Experiment)
            .where(tables.Experiment.id == experiment.id)
            .values(stopped_assignments_at=datetime.now(UTC), stopped_assignments_reason=StopAssignmentReason.END_DATE)
        )

    admin_api.update_experiment(
        experiment=experiment,
        session=xngin_session,
        body=UpdateExperimentRequest(end_date=datetime.now(UTC) + timedelta(days=7)),
    )

    xngin_session.refresh(experiment)
    assert experiment.stopped_assignments_at is None
    assert experiment.stopped_assignments_reason is None


@pytest.mark.parametrize(
    ("has_assignment", "participant_id", "sample_timestamp", "income"),
    [
        # These 2 will already exist in the database due to make_experiment_with_assignments
        (True, "p1", "2023", 0),
        (True, "p2", None, None),
        # These meet all the filters
        (True, 1, "2024-01-01", 0),
        (True, "2", "2026-02-01", 100000),
        # These don't meet all the filters
        (False, (1 << 63) - 1, "2024-01-01", 0),
        (False, 1, "2023-01-01T00:00:00Z", 0),
        (False, 1, "2026-01-01", 100001),
    ],
)
def test_get_or_create_assignment_for_participant_with_filters_in_online_freq_exp(
    xngin_session, testing_datasource, has_assignment, participant_id, sample_timestamp, income
):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        design_spec=OnlineFrequentistExperimentSpec(
            experiment_name="test experiment",
            description="test experiment",
            table_name=TESTING_DWH_TABLE_NAME,
            primary_key="id",
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime.now(UTC) + timedelta(days=1),
            arms=[Arm(arm_name="control", arm_description=""), Arm(arm_name="treatment", arm_description="")],
            strata=[],
            metrics=[DesignSpecMetricRequest(field_name="is_onboarded", metric_pct_change=0.1)],
            filters=[
                Filter(field_name="id", relation=Relation.EXCLUDES, value=[(1 << 63) - 1, None]),
                Filter(field_name="sample_timestamp", relation=Relation.BETWEEN, value=["2024-01-01T00:00:00Z", None]),
                Filter(field_name="income", relation=Relation.BETWEEN, value=[0, 100000]),
                Filter(field_name="gender", relation=Relation.INCLUDES, value=["M", None]),
            ],
        ),
    )
    experiment = make_experiment_with_assignments(xngin_session, testing_datasource.ds, experiment=experiment)
    xngin_session.refresh(experiment, ["arms"])

    participant_props = [
        ParticipantProperty(field_name="id", value=participant_id),
        ParticipantProperty(field_name="sample_timestamp", value=sample_timestamp),
        ParticipantProperty(field_name="income", value=income),
        # All our tests will infer a default gender=None
    ]
    response = get_or_create_assignment_for_participant(
        xngin_session, experiment, str(participant_id), create_if_none=True, properties=participant_props
    )

    assert response.experiment_id == experiment.id
    assert response.participant_id == str(participant_id)
    if has_assignment:
        assert response.assignment is not None
        assert response.assignment.arm_id in {arm.id for arm in experiment.arms}
    else:
        assert response.assignment is None


@pytest.mark.parametrize(
    ("has_assignment", "experiment_type", "create_if_none", "expected_exception"),
    [
        # Preassigned experiments can't add new assignments
        (False, ExperimentsType.FREQ_PREASSIGNED, False, does_not_raise()),
        (False, ExperimentsType.FREQ_PREASSIGNED, True, does_not_raise()),
        # if create_if_none is False, we should not create a new assignment
        (False, ExperimentsType.FREQ_ONLINE, False, does_not_raise()),
        (False, ExperimentsType.MAB_ONLINE, False, does_not_raise()),
        # but if create_if_none is True, we should create a new assignment
        (True, ExperimentsType.FREQ_ONLINE, True, does_not_raise()),
        (True, ExperimentsType.MAB_ONLINE, True, does_not_raise()),
        # CMAB experiments can query for assignments but NOT create at this endpoint
        (False, ExperimentsType.CMAB_ONLINE, False, does_not_raise()),
        (False, ExperimentsType.CMAB_ONLINE, True, pytest.raises(LateValidationError, match=r"use.+POST endpoint")),
    ],
)
def test_get_or_create_assignment_for_participant_without_filters(
    xngin_session,
    testing_datasource,
    has_assignment: bool,
    experiment_type: ExperimentsType,
    create_if_none: bool,
    expected_exception: AbstractContextManager,
):
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=experiment_type,
        end_date=datetime.now(UTC) + timedelta(days=1),
    )
    with expected_exception:
        response = get_or_create_assignment_for_participant(
            xngin_session, experiment, "user_id", create_if_none, properties=None
        )
        assert response.experiment_id == experiment.id
        assert response.participant_id == "user_id"
        assert (response.assignment is not None) == has_assignment


def test_record_bandit_outcome_does_not_update_arms(xngin_session, testing_datasource):
    """Recording outcomes only writes the draws; the arms change when update_bandit_arms_impl runs."""
    bandit_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.BETA,
        reward_type=LikelihoodTypes.BERNOULLI,
    )
    assignments = []
    for participant_id in ("participant-1", "participant-2"):
        assignment = create_assignment_for_participant(
            xngin_session,
            bandit_experiment,
            participant_id,
            random_state=66,
        )
        assert assignment is not None
        assignments.append(assignment)

    assigned_arm_ids = {assignment.arm_id for assignment in assignments}
    assert len(assigned_arm_ids) == 1
    assigned_arm = next(arm for arm in bandit_experiment.arms if arm.id in assigned_arm_ids)
    assert assigned_arm.alpha is not None
    assert assigned_arm.beta is not None
    initial_alpha = assigned_arm.alpha
    initial_beta = assigned_arm.beta

    for participant_id, outcome in (("participant-1", 1.0), ("participant-2", 0.0)):
        arm_id, context_vals = record_bandit_outcome_impl(
            xngin_session=xngin_session,
            experiment=bandit_experiment,
            participant_id=participant_id,
            outcome=outcome,
        )
        assert arm_id == assigned_arm.id
        assert context_vals is None

    # Both outcomes are recorded in the caller's transaction, and the arm is untouched.
    assert xngin_session.in_transaction()
    assert (assigned_arm.alpha, assigned_arm.beta) == (initial_alpha, initial_beta)
    xngin_session.commit()
    recorded_outcomes = dict(
        xngin_session.execute(
            select(tables.Draw.participant_id, tables.Draw.outcome).where(
                tables.Draw.experiment_id == bandit_experiment.id
            )
        ).all()
    )
    assert recorded_outcomes == {"participant-1": 1.0, "participant-2": 0.0}

    # The update applies both outcomes at once.
    update_bandit_arms_impl(xngin_session, bandit_experiment)
    xngin_session.commit()
    persisted_alpha, persisted_beta = (
        xngin_session.execute(select(tables.Arm.alpha, tables.Arm.beta).where(tables.Arm.id == assigned_arm.id))
    ).one()
    assert persisted_alpha == initial_alpha + 1
    assert persisted_beta == initial_beta + 1


def test_draws_record_arm_parameters_at_assignment(xngin_session, testing_datasource):
    """A draw keeps the parameters it was assigned under, even after the arms are updated."""
    bandit_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.BETA,
        reward_type=LikelihoodTypes.BERNOULLI,
    )
    assignment = create_assignment_for_participant(xngin_session, bandit_experiment, "participant-1", random_state=66)
    assert assignment is not None
    arm = next(arm for arm in bandit_experiment.arms if arm.id == assignment.arm_id)
    assert arm.alpha is not None
    assigned_alpha, assigned_beta = arm.alpha, arm.beta

    record_bandit_outcome_impl(xngin_session, bandit_experiment, "participant-1", 1.0)
    update_bandit_arms_impl(xngin_session, bandit_experiment)
    xngin_session.commit()

    draw = xngin_session.execute(
        select(tables.Draw.current_alpha, tables.Draw.current_beta).where(
            tables.Draw.experiment_id == bandit_experiment.id
        )
    ).one()
    assert (draw.current_alpha, draw.current_beta) == (assigned_alpha, assigned_beta)
    assert arm.alpha == assigned_alpha + 1


def test_update_bandit_arms_is_idempotent(xngin_session, testing_datasource):
    """Updates recompute from the initial prior, so repeating one never counts an outcome twice."""
    bandit_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.BETA,
        reward_type=LikelihoodTypes.BERNOULLI,
    )
    chosen_arm = bandit_experiment.arms[0]
    for participant_id in ("participant-1", "participant-2", "participant-3"):
        xngin_session.execute(
            insert(tables.Draw).values(
                experiment_id=bandit_experiment.id,
                participant_id=participant_id,
                arm_id=chosen_arm.id,
                context_vals=None,
            )
        )
    for participant_id, outcome in (("participant-1", 1.0), ("participant-2", 1.0), ("participant-3", 0.0)):
        record_bandit_outcome_impl(xngin_session, bandit_experiment, participant_id, outcome)

    for _ in range(3):
        update_bandit_arms_impl(xngin_session, bandit_experiment)
        xngin_session.commit()

    assert chosen_arm.alpha_init is not None
    assert chosen_arm.beta_init is not None
    assert chosen_arm.alpha == chosen_arm.alpha_init + 2
    assert chosen_arm.beta == chosen_arm.beta_init + 1
    # Arms without outcomes stay at their initial prior.
    for arm in bandit_experiment.arms[1:]:
        assert (arm.alpha, arm.beta) == (arm.alpha_init, arm.beta_init)


def test_update_bandit_arms_applies_cmab_contexts_in_one_batch(xngin_session, testing_datasource):
    """A CMAB update fits each arm to all of its outcomes and their contexts at once, from the initial prior."""
    bandit_experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.CMAB_ONLINE,
        prior_type=PriorTypes.NORMAL,
        reward_type=LikelihoodTypes.NORMAL,
    )
    first_arm, second_arm = bandit_experiment.arms[0], bandit_experiment.arms[1]
    # (arm, participant, context values for the experiment's two contexts, outcome). Each arm gets several
    # outcomes with different contexts, so the update has to stack them into a (T x d) context matrix.
    draws = [
        (first_arm, "p1", [0.0, 1.5], 2.0),
        (first_arm, "p2", [1.0, -0.5], 7.0),
        (first_arm, "p3", [1.0, 2.0], 4.0),
        (second_arm, "p4", [0.0, 0.3], -1.0),
        (second_arm, "p5", [1.0, 1.0], 3.5),
    ]
    for arm, participant_id, context_vals, _ in draws:
        xngin_session.execute(
            insert(tables.Draw).values(
                experiment_id=bandit_experiment.id,
                participant_id=participant_id,
                arm_id=arm.id,
                context_vals=context_vals,
            )
        )
    for _, participant_id, _, outcome in draws:
        _record_outcome_and_stats(xngin_session, bandit_experiment, participant_id, outcome)

    # Compute what each arm should become by calling the stats function directly on that arm's outcomes.
    expected = {}
    for arm in (first_arm, second_arm):
        arm_draws = [(context_vals, outcome) for draw_arm, _, context_vals, outcome in draws if draw_arm is arm]
        outcomes = [outcome for _, outcome in arm_draws]
        contexts = [context_vals for context_vals, _ in arm_draws]
        assert arm.mu_init is not None
        result = update_arm(
            experiment=bandit_experiment,
            arm_to_update=arm,
            outcomes=outcomes,
            contexts=contexts,
            llhood_sd=estimate_llhood_sd(
                np.full(2, arm.mu_init), OutcomeSums.from_outcomes(np.array(outcomes), np.array(contexts))
            ),
            from_initial_prior=True,
        )
        assert isinstance(result, UpdateTypeNormal)
        expected[arm.id] = result

    num_outcomes = update_bandit_arms_impl(xngin_session, bandit_experiment)
    xngin_session.commit()

    assert num_outcomes == len(draws)
    for arm in (first_arm, second_arm):
        assert arm.mu is not None
        assert arm.covariance is not None

        np.testing.assert_allclose(np.asarray(arm.mu), np.asarray(expected[arm.id].mu))
        np.testing.assert_allclose(np.asarray(arm.covariance), np.asarray(expected[arm.id].covariance))
        # The posterior has moved away from the initial prior.
        assert arm.mu != [arm.mu_init] * len(arm.mu)


type OutcomeStats = tuple[int, float, list[float], list[list[float]]]


def read_bandit_arm_outcome_stats(xngin_session: Session, experiment_id: str) -> dict[str, OutcomeStats]:
    """Stats by arm, as (population, outcome_squared, context_outcome, context_outer_product)."""
    stats = tables.BanditArmOutcomeStats
    rows = xngin_session.execute(
        select(
            stats.arm_id,
            stats.population,
            stats.outcome_squared,
            stats.context_outcome,
            stats.context_outer_product,
        )
        .join(tables.Arm, tables.Arm.id == stats.arm_id)
        .where(tables.Arm.experiment_id == experiment_id)
    ).all()
    return {row.arm_id: (row[1], row[2], row[3], row[4]) for row in rows}


def assert_outcome_stats(actual: OutcomeStats, outcomes: list[float], contexts: list[list[float]]) -> None:
    """The stats equal the same sums computed from all outcomes at once, including the shapes of the arrays."""
    population, outcome_squared, context_outcome, context_outer_product = actual
    y, x = np.array(outcomes), np.array(contexts)
    assert population == len(outcomes)
    assert outcome_squared == pytest.approx(y @ y)
    np.testing.assert_allclose(np.array(context_outcome), x.T @ y, atol=1e-9, strict=True)
    np.testing.assert_allclose(np.array(context_outer_product), x.T @ x, atol=1e-9, strict=True)


def assert_bandit_arm_outcome_stats_match_draws(xngin_session: Session, experiment_id: str) -> dict[str, OutcomeStats]:
    """Each arm's running outcome stats equal the same statistics computed from its draws in one pass."""
    outcomes = defaultdict(list)
    contexts = defaultdict(list)
    for arm_id, outcome, context_vals in xngin_session.execute(
        select(tables.Draw.arm_id, tables.Draw.outcome, tables.Draw.context_vals).where(
            tables.Draw.experiment_id == experiment_id, tables.Draw.outcome.is_not(None)
        )
    ):
        outcomes[arm_id].append(outcome)
        contexts[arm_id].append([1.0] if context_vals is None else context_vals)
    actual = read_bandit_arm_outcome_stats(xngin_session, experiment_id)
    assert actual.keys() == outcomes.keys()
    for arm_id, stats in actual.items():
        assert_outcome_stats(stats, outcomes[arm_id], contexts[arm_id])
    return actual


def test_update_bandit_arm_outcome_stats_first_outcome_starts_the_stats(xngin_session, testing_datasource):
    experiment = insert_experiment_and_arms(
        xngin_session, testing_datasource.ds, experiment_type=ExperimentsType.MAB_ONLINE
    )
    arm = experiment.arms[0]

    update_bandit_arm_outcome_stats_impl(xngin_session, arm.id, 4.5, None)
    xngin_session.commit()

    assert read_bandit_arm_outcome_stats(xngin_session, experiment.id) == {arm.id: (1, 20.25, [4.5], [[1.0]])}


def test_update_bandit_arm_outcome_stats_matches_batch_statistics(xngin_session, testing_datasource):
    """Folding outcomes in one at a time gives each arm the same sums as all its outcomes at once."""
    experiment = insert_experiment_and_arms(
        xngin_session, testing_datasource.ds, experiment_type=ExperimentsType.MAB_ONLINE
    )
    first_arm, second_arm = experiment.arms[0], experiment.arms[1]
    outcomes = {
        first_arm.id: [2.0, -1.5, 7.25, 0.0, 3.5],
        second_arm.id: [1e6 + 0.1, 1e6 + 0.2, 1e6 + 0.4],
    }
    for arm_id, values in outcomes.items():
        for value in values:
            update_bandit_arm_outcome_stats_impl(xngin_session, arm_id, value, None)
    xngin_session.commit()

    stats = read_bandit_arm_outcome_stats(xngin_session, experiment.id)
    assert stats.keys() == outcomes.keys()
    for arm_id, values in outcomes.items():
        assert_outcome_stats(stats[arm_id], values, [[1.0]] * len(values))
        population, outcome_squared, (outcome_sum,), _ = stats[arm_id]
        # Raw sums lose some precision when outcomes are large relative to their spread, as on the second arm.
        assert outcome_squared / population - (outcome_sum / population) ** 2 == pytest.approx(np.var(values), abs=1e-2)


def test_update_bandit_arm_outcome_stats_sums_contexts_elementwise(xngin_session, testing_datasource):
    """Later outcomes are added to the context arrays elementwise, so the arrays keep their shape."""
    experiment = insert_experiment_and_arms(
        xngin_session, testing_datasource.ds, experiment_type=ExperimentsType.CMAB_ONLINE
    )
    arm = experiment.arms[0]
    outcomes = [2.0, -1.5, 7.25]
    contexts = [[1.0, 2.0, 0.5], [0.0, -3.0, 4.0], [2.5, 1.0, -1.0]]
    for outcome, context_vals in zip(outcomes, contexts, strict=True):
        update_bandit_arm_outcome_stats_impl(xngin_session, arm.id, outcome, context_vals)
    xngin_session.commit()

    stats = read_bandit_arm_outcome_stats(xngin_session, experiment.id)
    assert stats.keys() == {arm.id}
    assert_outcome_stats(stats[arm.id], outcomes, contexts)


def _record_outcome_and_stats(
    xngin_session: Session, experiment: tables.Experiment, participant_id: str, outcome: float
) -> None:
    """Record the outcome on the participant's draw and in the arm's stats, as the API and the worker do."""
    arm_id, context_vals = record_bandit_outcome_impl(xngin_session, experiment, participant_id, outcome)
    update_bandit_arm_outcome_stats_impl(xngin_session, arm_id, outcome, context_vals)


def _record_outcomes_on_arm(
    xngin_session: Session, experiment: tables.Experiment, arm: tables.Arm, outcomes: list[tuple[str, float]]
) -> None:
    """Insert a draw on the arm for each participant, then record the participant's outcome on it."""
    for participant_id, _ in outcomes:
        xngin_session.execute(
            insert(tables.Draw).values(
                experiment_id=experiment.id, participant_id=participant_id, arm_id=arm.id, context_vals=None
            )
        )
    for participant_id, outcome in outcomes:
        _record_outcome_and_stats(xngin_session, experiment, participant_id, outcome)


def _flat_params(params: tables.Arm | UpdateTypeBeta | UpdateTypeNormal) -> np.ndarray:
    """An arm's (or an update result's) parameters as one flat array, so either prior type compares with allclose."""
    if isinstance(params, UpdateTypeBeta) or (isinstance(params, tables.Arm) and params.alpha is not None):
        return np.array([params.alpha, params.beta], dtype=float)
    assert params.mu is not None
    assert params.covariance is not None
    return np.concatenate([np.ravel(params.mu), np.ravel(params.covariance)])


@pytest.mark.parametrize(
    ("prior_type", "reward_type", "exact"),
    [
        # Conjugate model: applying outcomes in batches gives exactly the all-at-once posterior.
        pytest.param(PriorTypes.BETA, LikelihoodTypes.BERNOULLI, True, id="beta-bernoulli"),
        # The Laplace approximation is only approximately the same when applied in batches.
        pytest.param(PriorTypes.NORMAL, LikelihoodTypes.BERNOULLI, False, id="normal-bernoulli-laplace"),
    ],
)
def test_update_bandit_arms_applies_only_new_outcomes(
    xngin_session, testing_datasource, prior_type: PriorTypes, reward_type: LikelihoodTypes, exact: bool
):
    """A second update starts from the arm's current parameters and applies only the outcomes recorded since."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=prior_type,
        reward_type=reward_type,
    )
    arm = experiment.arms[0]
    first_batch = [("p1", 1.0), ("p2", 0.0), ("p3", 1.0)]
    second_batch = [("p4", 1.0), ("p5", 0.0)]

    _record_outcomes_on_arm(xngin_session, experiment, arm, first_batch)
    assert update_bandit_arms_impl(xngin_session, experiment) == len(first_batch)
    xngin_session.commit()

    _record_outcomes_on_arm(xngin_session, experiment, arm, second_batch)
    # What the second update should give: the second batch alone, applied to the arm's current parameters.
    expected = update_arm(experiment=experiment, arm_to_update=arm, outcomes=[outcome for _, outcome in second_batch])
    assert update_bandit_arms_impl(xngin_session, experiment) == len(second_batch)
    xngin_session.commit()

    np.testing.assert_allclose(_flat_params(arm), _flat_params(expected))
    if exact:
        # For the conjugate model, that is the same as fitting every outcome at once from the prior.
        from_prior = update_arm(
            experiment=experiment,
            arm_to_update=arm,
            outcomes=[outcome for _, outcome in first_batch + second_batch],
            from_initial_prior=True,
        )
        np.testing.assert_allclose(_flat_params(arm), _flat_params(from_prior))

    # Every outcome is now marked applied, so another update has nothing to do and leaves the arm unchanged.
    unapplied = xngin_session.scalars(
        select(tables.Draw.participant_id).where(
            tables.Draw.experiment_id == experiment.id, tables.Draw.applied_at.is_(None)
        )
    ).all()
    assert unapplied == []
    params_after_second_update = _flat_params(arm)
    assert update_bandit_arms_impl(xngin_session, experiment) == 0
    xngin_session.commit()
    np.testing.assert_allclose(_flat_params(arm), params_after_second_update)


def test_update_bandit_arms_estimates_normal_normal_spread_from_all_outcomes(xngin_session, testing_datasource):
    """Updates apply only new outcomes, weighted by a spread estimated from all outcomes; a rebuild reapplies all."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.NORMAL,
        reward_type=LikelihoodTypes.NORMAL,
    )
    arm, arm_without_outcomes = experiment.arms[0], experiment.arms[1]
    initial_params = _flat_params(arm_without_outcomes)
    assert arm.mu_init is not None
    mu_init = np.array([arm.mu_init])
    batches = [[("p1", 60.0)], [("p2", 105.0), ("p3", 90.0)], [("p4", 120.0)]]
    outcomes: list[float] = []
    llhood_sd = 0.0
    for batch in batches:
        _record_outcomes_on_arm(xngin_session, experiment, arm, batch)
        new_outcomes = [outcome for _, outcome in batch]
        outcomes.extend(new_outcomes)
        sums = OutcomeSums.from_outcomes(np.array(outcomes), np.ones((len(outcomes), 1)))
        llhood_sd = estimate_llhood_sd(mu_init, sums)
        expected = update_arm(experiment=experiment, arm_to_update=arm, outcomes=new_outcomes, llhood_sd=llhood_sd)
        assert update_bandit_arms_impl(xngin_session, experiment) == len(batch)
        xngin_session.commit()
        np.testing.assert_allclose(_flat_params(arm), _flat_params(expected))

    params_after_last_batch = _flat_params(arm)
    assert update_bandit_arms_impl(xngin_session, experiment) == 0
    np.testing.assert_allclose(_flat_params(arm), params_after_last_batch)

    # A rebuild applies every outcome with the latest estimate, so repeating it gives the same parameters.
    expected = update_arm(
        experiment=experiment, arm_to_update=arm, outcomes=outcomes, llhood_sd=llhood_sd, from_initial_prior=True
    )
    for _ in range(2):
        assert update_bandit_arms_impl(xngin_session, experiment, update_from_initial_prior=True) == len(outcomes)
        xngin_session.commit()
        np.testing.assert_allclose(_flat_params(arm), _flat_params(expected))
    np.testing.assert_allclose(_flat_params(arm_without_outcomes), initial_params)


@pytest.mark.parametrize(
    ("experiment_type", "outcome_contexts", "analysis_context"),
    [
        (ExperimentsType.MAB_ONLINE, None, None),
        (ExperimentsType.CMAB_ONLINE, [[0.0, 1.5], [1.0, -0.5], [1.0, 2.0], [0.0, 0.3]], [1.0, 0.5]),
    ],
)
def test_analyze_bandit_normal_normal_estimates_spread_per_arm(
    xngin_session, testing_datasource, experiment_type, outcome_contexts, analysis_context
):
    """An arm with outcomes keeps its own spread estimate when other arms have no outcomes and use the default."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=experiment_type,
        prior_type=PriorTypes.NORMAL,
        reward_type=LikelihoodTypes.NORMAL,
    )
    arm_with_outcomes = experiment.arms[0]
    # Few enough outcomes that the estimate uses the arm's initial prior rather than a least-squares fit.
    outcomes = [60.0, 105.0, 90.0, 120.0]
    for i, outcome in enumerate(outcomes):
        context_vals = None if outcome_contexts is None else outcome_contexts[i]
        update_bandit_arm_outcome_stats_impl(xngin_session, arm_with_outcomes.id, outcome, context_vals)
    xngin_session.commit()

    contexts = np.ones((len(outcomes), 1)) if outcome_contexts is None else np.array(outcome_contexts)
    assert arm_with_outcomes.mu_init is not None
    estimated_sd = estimate_llhood_sd(
        np.full(contexts.shape[1], arm_with_outcomes.mu_init),
        OutcomeSums.from_outcomes(np.array(outcomes), contexts),
    )
    assert estimated_sd != pytest.approx(DEFAULT_LLHOOD_SD)

    analysis = analyze_experiment_bandit_impl(xngin_session, experiment, context_vals=analysis_context)

    analyses = {arm_analysis.arm_id: arm_analysis for arm_analysis in analysis.arm_analyses}
    assert analyses.keys() == {arm.id for arm in experiment.arms}
    context = np.array([1.0] if analysis_context is None else analysis_context)
    for arm in experiment.arms:
        llhood_sd = estimated_sd if arm is arm_with_outcomes else DEFAULT_LLHOOD_SD
        assert arm.sigma_init is not None
        # sigma_init is the prior variance of each parameter.
        expected_stdev = np.sqrt(arm.sigma_init * (context @ context) + llhood_sd**2)
        # The arms have not been updated, so the posterior still equals the prior.
        assert analyses[arm.id].prior_pred_stdev == pytest.approx(expected_stdev)
        assert analyses[arm.id].post_pred_stdev == pytest.approx(expected_stdev)


def test_update_bandit_arms_rebuilds_from_the_prior_when_nothing_was_applied(xngin_session, testing_datasource):
    """Arms updated before applied_at existed have stale parameters; their first update starts from the prior."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.BETA,
        reward_type=LikelihoodTypes.BERNOULLI,
    )
    arm = experiment.arms[0]
    assert arm.alpha_init is not None
    assert arm.beta_init is not None
    # Stand-in for parameters written by older code (e.g. double counted), with outcomes never marked applied.
    arm.alpha, arm.beta = 50.0, 50.0
    _record_outcomes_on_arm(xngin_session, experiment, arm, [("p1", 1.0), ("p2", 1.0), ("p3", 0.0)])
    xngin_session.commit()

    update_bandit_arms_impl(xngin_session, experiment)
    xngin_session.commit()

    assert (arm.alpha, arm.beta) == (arm.alpha_init + 2, arm.beta_init + 1)


def test_rolled_back_update_leaves_outcomes_for_the_next_update(xngin_session, testing_datasource):
    """The applied marks roll back with the arm parameters, so a failed update loses no outcomes."""
    experiment = insert_experiment_and_arms(
        xngin_session,
        testing_datasource.ds,
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.BETA,
        reward_type=LikelihoodTypes.BERNOULLI,
    )
    arm = experiment.arms[0]
    _record_outcomes_on_arm(xngin_session, experiment, arm, [("p1", 1.0), ("p2", 0.0)])
    xngin_session.commit()

    # The update runs, but its transaction never commits (as when a worker run fails partway).
    update_bandit_arms_impl(xngin_session, experiment)
    xngin_session.rollback()

    assert (arm.alpha, arm.beta) == (arm.alpha_init, arm.beta_init)
    assert update_bandit_arms_impl(xngin_session, experiment) == 2
    xngin_session.commit()
    assert arm.alpha_init is not None
    assert arm.beta_init is not None
    assert (arm.alpha, arm.beta) == (arm.alpha_init + 1, arm.beta_init + 1)


def test_analyze_experiment_freq_impl_with_no_outcomes_for_any_arms(xngin_session, testing_datasource):
    experiment, _ = make_insertable_experiment(
        testing_datasource.ds,
        ExperimentState.ASSIGNED,
        experiment_type=ExperimentsType.FREQ_ONLINE,
    )
    xngin_session.add(experiment)
    xngin_session.commit()
    # Just use a one-time metric, simulating some rows having NULL.
    # (We don't actually have to set a new DesignSpec on the experiment in this test.)
    design_metric = [DesignSpecMetricRequest(field_name="is_onboarded_onetime", metric_pct_change=0.1)]

    # Add assignments known to have NULL. (first 500k rows are NULL, remaining copy is_onboarded)
    experiment_id = experiment.id
    arm1_id = experiment.arms[0].id
    arm2_id = experiment.arms[1].id
    arm_assignments = [
        tables.ArmAssignment(
            experiment_id=experiment_id,
            participant_id="1",
            arm_id=arm1_id,
            strata=[],
        ),
        tables.ArmAssignment(
            experiment_id=experiment_id,
            participant_id="2",
            arm_id=arm2_id,
            strata=[],
        ),
    ]
    xngin_session.add_all(arm_assignments)
    xngin_session.add_all([
        tables.ArmStats(arm_id=arm1_id, population=1),
        tables.ArmStats(arm_id=arm2_id, population=1),
    ])
    xngin_session.commit()
    xngin_session.refresh(experiment, ["arms", "arm_assignments"])

    analysis = analyze_experiment_freq_impl(
        xngin_session, testing_datasource.ds.get_config(), experiment, arm1_id, design_metric
    )
    assert analysis is not None
    assert analysis.experiment_id == experiment.id
    assert analysis.created_at is not None
    assert len(analysis.metric_analyses) == 1
    metric_analysis = analysis.metric_analyses[0]
    assert metric_analysis.metric_name == design_metric[0].field_name
    assert len(metric_analysis.arm_analyses) == 2
    for arm_analysis in metric_analysis.arm_analyses:
        assert arm_analysis.arm_id in {arm1_id, arm2_id}
        assert arm_analysis.estimate is not None and np.isnan(arm_analysis.estimate)
        assert arm_analysis.mean is not None and np.isnan(arm_analysis.mean)
        assert arm_analysis.p_value is not None and np.isnan(arm_analysis.p_value)
        assert arm_analysis.t_stat is not None and np.isnan(arm_analysis.t_stat)
        assert arm_analysis.std_error is not None and np.isnan(arm_analysis.std_error)
        assert arm_analysis.ci_lower is not None and np.isnan(arm_analysis.ci_lower)
        assert arm_analysis.ci_upper is not None and np.isnan(arm_analysis.ci_upper)
        assert arm_analysis.mean_ci_lower is not None and np.isnan(arm_analysis.mean_ci_lower)
        assert arm_analysis.mean_ci_upper is not None and np.isnan(arm_analysis.mean_ci_upper)
        assert arm_analysis.num_missing_values == -1


def test_convert_assignment_results_to_assign_summary_includes_cluster_counts():
    """Cluster counts are mapped to arm metadata when present."""
    arms = [
        tables.Arm(id="arm_1", name="control", description="Control", position=1),
        tables.Arm(id="arm_2", name="treatment", description="Treatment", position=2),
    ]
    assignment_result = AssignmentResult(
        treatment_ids=[0, 0, 1, 1, 1],
        stratum_ids=[0, 0, 1, 1, 1],
        balance_result=None,
        stratum_cols=[],
        arm_pop=np.array([2, 3]),
        arm_cluster_pop=np.array([1, 2]),
    )

    summary = convert_assignment_results_to_assign_summary(arms, assignment_result, balance_check=None)

    assert summary.sample_size == 5
    assert summary.arm_sizes is not None
    assert [(arm_size.arm.arm_id, arm_size.size, arm_size.cluster_count) for arm_size in summary.arm_sizes] == [
        ("arm_1", 2, 1),
        ("arm_2", 3, 2),
    ]


def test_arm_population_counter(xngin_session, testing_datasource):
    """Verify population is incremented on single insert and readable via get_assign_summary."""
    experiment = insert_experiment_and_arms(
        xngin_session, testing_datasource.ds, experiment_type=ExperimentsType.FREQ_ONLINE
    )

    # Initially no arm_stats rows exist, so get_assign_summary returns zeros
    experiment = get_experiment_preloaded(xngin_session, experiment.id)
    assert all(arm.stats is None for arm in experiment.arms)
    summary = get_assign_summary(experiment.arms, experiment_type=ExperimentsType.FREQ_ONLINE, balance_check=None)
    assert summary.sample_size == 0
    assert summary.arm_sizes is not None
    assert all(a.size == 0 for a in summary.arm_sizes)

    # Single assignment upserts arm_stats and increments population
    result = create_assignment_for_participant(
        xngin_session=xngin_session,
        experiment=experiment,
        participant_id="p1",
    )
    assert result is not None

    # Verify arm_stats row was created
    arm_stat = xngin_session.get(tables.ArmStats, result.arm_id)
    assert arm_stat is not None
    assert arm_stat.population == 1

    # The upsert bypassed the ORM, so the arms loaded at the start of this test still show no stats. Expire them to
    # simulate a new request's fresh session with no stats loaded, so that get_assign_summary reflects the new count.
    xngin_session.expire_all()
    experiment = get_experiment_preloaded(xngin_session, experiment.id)
    summary = get_assign_summary(experiment.arms, experiment_type=ExperimentsType.FREQ_ONLINE, balance_check=None)
    assert summary.sample_size == 1
    assert summary.arm_sizes is not None
    assert {a.arm.arm_id: a.size for a in summary.arm_sizes}[result.arm_id] == 1


@contextmanager
def capture_statements(session: Session) -> Generator[list[str]]:
    """Collects the SQL statements this session sends to the database while the context is open."""
    statements: list[str] = []

    def record(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    connection = session.connection()
    event.listen(connection, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(connection, "before_cursor_execute", record)


def test_list_experiments_query_count_does_not_grow_with_experiments(xngin_session, testing_datasource):
    """Listing variable-sized experiments loads in a fixed number of queries (an N+1 queries regression test)."""

    def _list_org_experiments() -> tuple[list[str], ListExperimentsResponse]:
        # Expire everything already loaded so that every list call issues the same queries.
        xngin_session.expire_all()
        with capture_statements(xngin_session) as statements:
            response = experiments_common.list_organization_or_datasource_experiments_impl(
                xngin_session, organization_id=testing_datasource.organization_id
            )
        return statements, response

    # First test listing of two experiments (1 clustered, 1 individual)
    clustered = create_experiment_impl(
        request=CreateExperimentRequest(design_spec=make_design_spec_clustered(desired_n=100, desired_n_clusters=4)),
        datasource=testing_datasource.ds,
        xngin_session=xngin_session,
        stratify_on_metrics=False,
        random_state=42,
        validated_webhooks=[],
    )
    individual = insert_experiment_and_arms(xngin_session, testing_datasource.ds)
    xngin_session.add_all([
        tables.ArmStats(arm_id=individual.arms[0].id, population=5),
        tables.ArmStats(arm_id=individual.arms[1].id, population=6),
    ])
    xngin_session.commit()

    statements_for_two, response = _list_org_experiments()
    # 6 queries: experiment, webhooks, contexts, arm+armstats, fields+filters, datasource.
    # The datasource fetch is a lazy load of datasource.config from get_spreadsheet_full_url(),
    # once per distinct datasource rather than once per experiment.
    assert len(statements_for_two) == 6
    assert len(response.items) == 2
    summaries = {item.experiment_id: item.assign_summary for item in response.items}

    clustered_summary = summaries[clustered.experiment_id]
    assert clustered_summary is not None
    assert clustered_summary.arm_sizes is not None
    assert clustered.assign_summary is not None
    assert clustered_summary.arm_sizes == clustered.assign_summary.arm_sizes
    assert sum(arm_size.cluster_count or 0 for arm_size in clustered_summary.arm_sizes) == 4

    individual_summary = summaries[individual.id]
    assert individual_summary is not None
    assert individual_summary.arm_sizes is not None
    assert [(a.arm.arm_id, a.size, a.cluster_count) for a in individual_summary.arm_sizes] == [
        (individual.arms[0].id, 5, None),
        (individual.arms[1].id, 6, None),
    ]
    assert individual_summary.sample_size == 11

    # Now add 3 more experiments whose arms have no arm_stats rows yet; they should report zero-sized arms.
    for _ in range(3):
        insert_experiment_and_arms(xngin_session, testing_datasource.ds)

    statements_for_five, response = _list_org_experiments()
    assert len(response.items) == 5
    for item in response.items:
        assert item.assign_summary is not None
        assert item.assign_summary.arm_sizes is not None
        if item.experiment_id not in summaries:
            assert [a.size for a in item.assign_summary.arm_sizes] == [0, 0]
            assert item.assign_summary.sample_size == 0

    # Finally verify we only issued 1 query for arm_stats regardless of the number of experiments.
    assert len(statements_for_five) == len(statements_for_two), statements_for_five
    assert sum("arm_stats" in statement for statement in statements_for_five) == 1


def _in_memory_experiment(
    experiment_type: ExperimentsType,
    reward_type: LikelihoodTypes = LikelihoodTypes.NORMAL,
    arms: list[tables.Arm] | None = None,
) -> tables.Experiment:
    """An in-memory (unpersisted) experiment with just the attributes make_sample_calls reads."""
    return tables.Experiment(
        id="exp_abc123",
        experiment_type=experiment_type.value,
        reward_type=reward_type.value,
        arms=arms or [],
    )


@pytest.mark.parametrize(
    ("reward_type", "expected_outcome"),
    [
        (LikelihoodTypes.BERNOULLI, 1),  # bernoulli MAB => binary
        (LikelihoodTypes.NORMAL, 1.5),  # normal MAB => real
    ],
)
def test_make_sample_calls_outcome_example_value(reward_type, expected_outcome):
    calls = make_sample_calls(_in_memory_experiment(ExperimentsType.MAB_ONLINE, reward_type=reward_type))
    assert calls is not None
    assert calls.calls[1].body == {"outcome": expected_outcome}
    assert calls.calls[1].example_response is not None
    assert calls.calls[1].example_response["arm_id"] == "<arm_id>"


def test_make_sample_calls_mab_dwh_get_assignment_only():
    # The outcome API rejects MAB-DWH, so no outcome example is emitted.
    calls = make_sample_calls(_in_memory_experiment(ExperimentsType.MAB_ONLINE_DWH))
    assert calls is not None
    assert [c.label for c in calls.calls] == ["Get assignment"]


def test_make_sample_calls_freq_online_without_filters_get_assignment_only():
    calls = make_sample_calls(_in_memory_experiment(ExperimentsType.FREQ_ONLINE))
    assert calls is not None
    assert [c.label for c in calls.calls] == ["Get assignment"]


def test_make_sample_calls_example_response_uses_baseline_arm():
    # Arms are ordered baseline-first, so the example must show the first arm's real id, not the
    # placeholder and not another arm.
    arms = [tables.Arm(id="arm_baseline", name="Control"), tables.Arm(id="arm_other", name="Treatment")]
    calls = make_sample_calls(_in_memory_experiment(ExperimentsType.FREQ_ONLINE, arms=arms))
    assert calls is not None
    assert calls.calls[0].example_response is not None
    assignment = calls.calls[0].example_response["assignment"]
    assert assignment["arm_id"] == "arm_baseline"
    assert assignment["arm_name"] == "Control"
