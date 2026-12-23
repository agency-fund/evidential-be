import pytest
from pydantic import ValidationError

from xngin.apiserver.limits import MAX_NUMBER_OF_FILTER_VALUES
from xngin.apiserver.routers.common_api_types import (
    CreateExperimentRequest,
    DesignSpecMetric,
    DesignSpecMetricRequest,
    Filter,
    MABDwhExperimentSpec,
    OnlineFrequentistExperimentSpec,
    PowerRequest,
    PreassignedFrequentistExperimentSpec,
    SampleCall,
    SampleCalls,
)
from xngin.apiserver.routers.common_enums import MetricType, Relation

VALID_COLUMN_NAMES = [
    "column_name",
    "Column_Name",
    "_hidden",
    "a123",
    "very_long_column_name_123",
    "123column",
    "column-name",
    "column.name",
    "column$name",
    "column name",
    "x" * 300,
]


@pytest.mark.parametrize("name", VALID_COLUMN_NAMES)
def test_valid_field_names(name):
    Filter(field_name=name, relation=Relation.INCLUDES, value=[1])


def test_boolean_filter_validation():
    with pytest.raises(ValueError) as excinfo:
        Filter(field_name="bool", relation=Relation.BETWEEN, value=[True, False])
    assert "Values do not support BETWEEN." in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        Filter(field_name="bool", relation=Relation.INCLUDES, value=[True, True, True])
    assert "Duplicate values" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        Filter(field_name="bool", relation=Relation.INCLUDES, value=[True, False, None])
    assert "allows all possible values" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        Filter(field_name="bool", relation=Relation.EXCLUDES, value=[True, False, None])
    assert "rejects all possible values" in str(excinfo.value)


INVALID_COLUMN_NAMES = [
    pytest.param("", "at least 1 character", id="empty"),
    pytest.param("x" * 301, "at most 300 characters", id="too-long"),
    pytest.param("column\nname", "must not contain control characters", id="newline"),
    pytest.param("column\x00name", "must not contain control characters", id="nul"),
    pytest.param("column\x7fname", "must not contain control characters", id="delete"),
    pytest.param("column\x85name", "must not contain control characters", id="next-line"),
]


@pytest.mark.parametrize(("name", "message"), INVALID_COLUMN_NAMES)
def test_invalid_field_names(name, message):
    with pytest.raises(ValidationError, match=message):
        Filter(field_name=name, relation=Relation.INCLUDES, value=[1])


VALID_BETWEEN = [
    ([1, 2], "integers"),
    ([1.0, 2.0], "floats"),
    (["a", "b"], "strings"),
    (["2025-01-01T00:00:00Z", "2025-10-01 00:00:00+00:00"], "iso8601 strings"),
    ([1, None], "with right None"),
    ([None, 1], "with left None"),
    ([1.0, 2], "float and int"),  # pydantic coerces to [1.0, 2.0]
    ([1.5, 2.5], "floats again"),
    ([0, 0, None], "two zeros and None"),
    ([1, 2, None], "between integers or None"),
    ([1, None, None], "greater than integer or None"),
    ([None, 1, None], "less than integer or None"),
]


@pytest.mark.parametrize(("value", "descr"), VALID_BETWEEN)
def test_between_relation(value, descr):
    filter_spec = Filter(field_name="col", relation=Relation.BETWEEN, value=value)
    assert filter_spec.value == value, f"Failed for case: {descr}"


INVALID_BETWEEN = [
    ([1], "single value"),
    ([1, 2, 3], "three values"),
    ([None, None], "both None"),
    ([None, None, None], "three None"),
    ([None, None, "None"], "bad 3rd value"),
    (["a", 1, None], "string and int and None"),
    ([1, "2"], "int and string int"),
    (["1", 2.0], "string int and float"),
    (["1.0", 2], "string float and int"),
    (["1.0", 2.0], "string float and float"),
    ([], "empty list"),
]


@pytest.mark.parametrize(("value", "descr"), INVALID_BETWEEN)
def test_between_relation_invalid(value, descr):
    # The third case occurs when Pydantic backtracks internally to solve the constraints on `value`.
    with pytest.raises(ValidationError, match=r"(BETWEEN relation|same type| validation errors )"):
        Filter(field_name="col", relation=Relation.BETWEEN, value=value)


VALID_OTHER = [
    (Relation.INCLUDES, [1, 2, 3]),
    (Relation.INCLUDES, ["a"]),
    (Relation.INCLUDES, [1.0, 2.0, 3.0]),
    (Relation.INCLUDES, [None, 1]),
    (Relation.INCLUDES, ["2020-01-01", None]),
    (Relation.EXCLUDES, [1.0, 2.0, 3.0]),
    (Relation.EXCLUDES, ["b"]),
    (Relation.EXCLUDES, [None, 1]),
    (Relation.EXCLUDES, [None, 1.0]),
    (Relation.EXCLUDES, ["2020-01-01", None]),
]


@pytest.mark.parametrize(("relation", "value"), VALID_OTHER)
def test_other_relations(relation, value):
    Filter(field_name="col", relation=relation, value=value)


def test_empty_value_list():
    for relation in (Relation.INCLUDES, Relation.EXCLUDES):
        with pytest.raises(ValidationError, match="value must be a non-empty list"):
            Filter(field_name="col", relation=relation, value=[])


def test_arm_weights_validation():
    """Test validation of arm_weights in PreassignedFrequentistExperimentSpec"""
    # Test: weights sum to 100 and match number of arms
    valid_spec = {
        "experiment_type": "freq_preassigned",
        "experiment_name": "test",
        "description": "test",
        "table_name": "dwh",
        "primary_key": "id",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "arms": [
            {"arm_name": "C", "arm_description": "C", "arm_weight": 20.0},
            {"arm_name": "T", "arm_description": "T", "arm_weight": 80.0},
        ],
        "strata": [],
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": [],
    }
    spec = PreassignedFrequentistExperimentSpec.model_validate(valid_spec)
    assert [arm.arm_weight for arm in spec.arms] == [20.0, 80.0]

    # Test: three arms with weights summing to 100
    valid_spec_3arms = valid_spec.copy()
    valid_spec_3arms["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": 20.1},
        {"arm_name": "T", "arm_description": "T", "arm_weight": 19.9},
        {"arm_name": "T2", "arm_description": "T2", "arm_weight": 60.0},
    ]
    spec = PreassignedFrequentistExperimentSpec.model_validate(valid_spec_3arms)
    assert spec.get_validated_arm_weights() == [20.1, 19.9, 60.0]

    # Invalid case: weights don't sum to 100
    invalid_sum = valid_spec.copy()
    invalid_sum["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": 30.0},
        {"arm_name": "T", "arm_description": "T", "arm_weight": 80.0},
    ]
    with pytest.raises(ValidationError, match="arm_weights must sum to 100"):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_sum)

    # Invalid case: number of weights doesn't match number of arms
    invalid_count = valid_spec.copy()
    invalid_count["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": 50.0},
        {"arm_name": "T", "arm_description": "T", "arm_weight": 50.0},
        {"arm_name": "T2", "arm_description": "T2"},  # missing arm_weight
    ]
    with pytest.raises(ValidationError, match=r"Number of arm weights \(2\) must match number of arms \(3\)"):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_count)

    # Invalid case: weights too small and large
    invalid_negative = valid_spec.copy()
    invalid_negative["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": -20.0},
        {"arm_name": "T", "arm_description": "T", "arm_weight": 120.0},
    ]
    with pytest.raises(
        ValidationError,
        match=r"(?s)Input should be greater than 0.*Input should be less than 100",
    ):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_negative)

    # Invalid case: zero weight
    invalid_zero = valid_spec.copy()
    invalid_zero["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": 0.0},
        {"arm_name": "T", "arm_description": "T", "arm_weight": 100.0},
    ]
    with pytest.raises(
        ValidationError,
        match=r"(?s)Input should be greater than 0.*Input should be less than 100",
    ):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_zero)

    invalid_inf = valid_spec.copy()
    invalid_inf["arms"] = [
        {"arm_name": "C", "arm_description": "C", "arm_weight": float("inf")},
        {"arm_name": "T", "arm_description": "T", "arm_weight": float("nan")},
    ]
    with pytest.raises(
        ValidationError,
        match=r"(?s)Input should be a finite number.*Input should be a finite number",
    ):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_inf)


def test_cluster_key_and_strata_are_mutually_exclusive():
    valid_spec = {
        "experiment_type": "freq_preassigned",
        "experiment_name": "test",
        "description": "test",
        "table_name": "dwh",
        "primary_key": "id",
        "cluster_key": "school_id",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "arms": [
            {"arm_name": "C", "arm_description": "C"},
            {"arm_name": "T", "arm_description": "T"},
        ],
        "strata": [{"field_name": "country"}],
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": [],
    }

    with pytest.raises(ValidationError, match="Cluster-randomized frequentist designs cannot also set strata"):
        PreassignedFrequentistExperimentSpec.model_validate(valid_spec)


def _preassigned_spec_payload(**overrides):
    payload = {
        "experiment_type": "freq_preassigned",
        "experiment_name": "test",
        "description": "test",
        "table_name": "dwh",
        "primary_key": "id",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "arms": [
            {"arm_name": "C", "arm_description": "C"},
            {"arm_name": "T", "arm_description": "T"},
        ],
        "strata": [],
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": [],
    }
    payload.update(overrides)
    return payload


def test_desired_n_clusters_requires_cluster_key():
    invalid_spec = _preassigned_spec_payload(desired_n_clusters=10)

    with pytest.raises(ValidationError, match="desired_n_clusters can only be set when cluster_key is set"):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_spec)


def test_preassigned_spec_allows_optional_sample_size():
    """Power check reuses this spec, so desired_n / desired_n_clusters stay optional here."""
    individual = PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload())
    assert individual.desired_n is None
    assert individual.desired_n_clusters is None

    clustered = PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(cluster_key="school_id"))
    assert clustered.desired_n is None
    assert clustered.desired_n_clusters is None


def test_create_experiment_request_requires_desired_n_for_individual_preassigned():
    with pytest.raises(ValidationError, match="Individual-randomized preassigned experiments must set desired_n"):
        CreateExperimentRequest.model_validate({"design_spec": _preassigned_spec_payload()})

    CreateExperimentRequest.model_validate({"design_spec": _preassigned_spec_payload(desired_n=100)})


def test_create_experiment_request_requires_desired_n_clusters_for_clustered_preassigned():
    clustered_without_n = _preassigned_spec_payload(cluster_key="school_id")
    with pytest.raises(ValidationError, match="Cluster-randomized preassigned experiments must set desired_n_clusters"):
        CreateExperimentRequest.model_validate({"design_spec": clustered_without_n})

    CreateExperimentRequest.model_validate({
        "design_spec": _preassigned_spec_payload(cluster_key="school_id", desired_n_clusters=10)
    })


def test_mab_dwh_primary_key_and_target_must_differ():
    """MABDwhExperimentSpec rejects a target_field_name equal to its primary_key."""
    valid_spec = {
        "experiment_type": "mab_online_dwh",
        "experiment_name": "test",
        "description": "test",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "table_name": "dwh",
        "primary_key": "id",
        "target_field_name": "is_onboarded",
        "arms": [
            {"arm_name": "C", "arm_description": "C", "alpha_init": 50.0, "beta_init": 1.0},
            {"arm_name": "T", "arm_description": "T", "alpha_init": 1.0, "beta_init": 50.0},
        ],
    }
    # Distinct primary_key/target validates fine.
    spec = MABDwhExperimentSpec.model_validate(valid_spec)
    assert spec.primary_key != spec.target_field_name

    # Equal primary_key/target is rejected.
    invalid_spec = valid_spec.copy()
    invalid_spec["target_field_name"] = invalid_spec["primary_key"]
    with pytest.raises(ValidationError, match="primary_key and target_field_name must refer to different columns"):
        MABDwhExperimentSpec.model_validate(invalid_spec)


def test_mab_dwh_rejects_autofail():
    """MABDwhExperimentSpec rejects enable_autofail=True; autofail isn't supported for DWH experiments."""
    valid_spec = {
        "experiment_type": "mab_online_dwh",
        "experiment_name": "test",
        "description": "test",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "table_name": "dwh",
        "primary_key": "id",
        "target_field_name": "is_onboarded",
        "arms": [
            {"arm_name": "C", "arm_description": "C", "alpha_init": 50.0, "beta_init": 1.0},
            {"arm_name": "T", "arm_description": "T", "alpha_init": 1.0, "beta_init": 50.0},
        ],
    }
    spec = MABDwhExperimentSpec.model_validate(valid_spec)
    assert spec.enable_autofail is False

    invalid_spec = valid_spec.copy()
    invalid_spec["enable_autofail"] = "True"
    with pytest.raises(ValidationError, match="Autofail is not supported for"):
        MABDwhExperimentSpec.model_validate(invalid_spec)


def test_sample_calls_labels_must_be_unique():
    def call(label):
        return SampleCall(label=label, method="GET", path="/v1/x", headers={})

    # Distinct labels validate fine.
    SampleCalls(calls=[call("Get assignment"), call("Update outcome")])

    # Duplicate labels are rejected (the FE keys its rendered list on them).
    with pytest.raises(ValidationError, match="calls must have unique labels"):
        SampleCalls(calls=[call("Get assignment"), call("Get assignment")])


def test_design_spec_metric_request_baseline_stats_all_or_none():
    # No baseline stats is valid.
    no_stats = DesignSpecMetricRequest(field_name="metric1", metric_pct_change=0.1)
    assert no_stats.has_baseline_stats is False

    # All baseline stats together is valid.
    full_stats = DesignSpecMetricRequest(
        field_name="metric1",
        metric_pct_change=0.1,
        metric_type=MetricType.NUMERIC,
        metric_baseline=100.0,
        metric_stddev=15.0,
        available_nonnull_n=900,
        available_n=1000,
    )
    assert full_stats.has_baseline_stats is True

    # A partial set of baseline stats is rejected. First create without validation.
    partial_stats = DesignSpecMetricRequest.model_construct(
        field_name="metric1", metric_pct_change=0.1, metric_baseline=100.0
    )

    # If such a model were normally validated, it would raise a validation error.
    with pytest.raises(ValidationError, match="must all be set together"):
        DesignSpecMetricRequest.model_validate(partial_stats.model_dump())

    # But even on the unvalidated model, has_baseline_stats works as a manual check.
    assert partial_stats.has_baseline_stats is False


def test_design_spec_metric_has_cluster_stats():
    full = DesignSpecMetricRequest(field_name="metric1", metric_pct_change=0.1, icc=0.02, avg_cluster_size=10, cv=0.1)
    assert full.has_cluster_stats is True

    none = DesignSpecMetricRequest(field_name="metric1", metric_pct_change=0.1)
    assert none.has_cluster_stats is False

    # A partial trio would fail validation; on an unvalidated model has_cluster_stats still says no.
    partial = DesignSpecMetricRequest.model_construct(field_name="metric1", metric_pct_change=0.1, icc=0.02)
    assert partial.has_cluster_stats is False


def test_design_spec_metric_request_stddev_requires_numeric():
    with pytest.raises(ValidationError, match="metric_stddev may only be set for NUMERIC metrics"):
        DesignSpecMetricRequest(
            field_name="metric1",
            metric_pct_change=0.1,
            metric_type=MetricType.BINARY,
            metric_baseline=0.4,
            metric_stddev=0.2,
            available_nonnull_n=900,
            available_n=1000,
        )


def test_design_spec_metric_request_to_design_spec_metric():
    request = DesignSpecMetricRequest(
        field_name="metric1",
        metric_pct_change=0.1,
        icc=0.05,
        avg_cluster_size=20.0,
        cv=0.3,
        metric_type=MetricType.NUMERIC,
        metric_baseline=100.0,
        metric_stddev=15.0,
        available_nonnull_n=900,
        available_n=1000,
        available_n_clusters=50,
    )
    metric = request.to_design_spec_metric()
    assert metric == DesignSpecMetric(
        field_name="metric1",
        metric_pct_change=0.1,
        icc=0.05,
        avg_cluster_size=20.0,
        cv=0.3,
        metric_type=MetricType.NUMERIC,
        metric_baseline=100.0,
        metric_stddev=15.0,
        available_nonnull_n=900,
        available_n=1000,
        available_n_clusters=50,
    )


def test_desired_ns_clusters_requires_cluster_key():
    invalid_spec = {
        "experiment_type": "freq_preassigned",
        "experiment_name": "test",
        "description": "test",
        "table_name": "dwh",
        "primary_key": "id",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": "2024-12-31T00:00:00+00:00",
        "arms": [
            {"arm_name": "C", "arm_description": "C"},
            {"arm_name": "T", "arm_description": "T"},
        ],
        "strata": [],
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": [],
        "desired_ns_clusters": [10, 20],
    }

    with pytest.raises(ValidationError, match="desired_ns_clusters can only be set when cluster_key is set"):
        PreassignedFrequentistExperimentSpec.model_validate(invalid_spec)


def test_power_request_available_n_clusters_requires_cluster_key():
    metrics = [{"field_name": "metric1", "metric_pct_change": 0.1, "available_n_clusters": 12}]
    PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "cluster_key": "school_id", "metrics": metrics})

    with pytest.raises(ValidationError, match="available_n_clusters can only be set when cluster_key is set"):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "metrics": metrics})


def test_power_request_available_n_clusters_must_be_at_least_one():
    metrics = [{"field_name": "metric1", "metric_pct_change": 0.1, "available_n_clusters": 0}]
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "cluster_key": "school_id", "metrics": metrics})


@pytest.mark.parametrize(
    ("end_date", "valid"),
    [("2024-01-02T00:00:00+00:00", True), ("2024-01-01T00:00:00+00:00", True), ("2023-12-31T00:00:00+00:00", False)],
    ids=["after", "same", "before"],
)
def test_end_date_must_not_precede_start_date(end_date, valid):
    spec = {
        "experiment_type": "freq_preassigned",
        "experiment_name": "test",
        "description": "test",
        "table_name": "dwh",
        "primary_key": "id",
        "start_date": "2024-01-01T00:00:00+00:00",
        "end_date": end_date,
        "arms": [{"arm_name": "C", "arm_description": "C"}, {"arm_name": "T", "arm_description": "T"}],
        "strata": [],
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": [],
    }
    if valid:
        PreassignedFrequentistExperimentSpec.model_validate(spec)
    else:
        with pytest.raises(ValidationError, match="end_date must not be before start_date"):
            PreassignedFrequentistExperimentSpec.model_validate(spec)


def _one_time_metric(field_name: str, *, use_one_time_metric: bool) -> dict:
    # Clients send only the toggle; the server derives is_one_time_eligible during the power check.
    return {
        "field_name": field_name,
        "metric_pct_change": 0.1,
        "use_one_time_metric": use_one_time_metric,
    }


def test_one_time_metric_allowed_on_primary_metric():
    metrics = [
        _one_time_metric("primary", use_one_time_metric=True),
        _one_time_metric("second", use_one_time_metric=False),
    ]

    spec = PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(metrics=metrics))
    assert spec.metrics[0].use_one_time_metric

    power_request = PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "metrics": metrics})
    assert power_request.metrics[0].use_one_time_metric


def test_one_time_metric_rejected_on_secondary_metric():
    metrics = [
        _one_time_metric("primary", use_one_time_metric=False),
        _one_time_metric("second", use_one_time_metric=True),
    ]
    expected = 'use_one_time_metric can only be set on the primary metric .* "second"'

    with pytest.raises(ValidationError, match=expected):
        PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(metrics=metrics))

    with pytest.raises(ValidationError, match=expected):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "metrics": metrics})


def test_repeated_metrics_rejected():
    metrics = [
        {"field_name": "income", "metric_pct_change": 0.1},
        {"field_name": "age", "metric_pct_change": 0.1},
        {"field_name": "income", "metric_pct_change": 0.2},
        {"field_name": "age", "metric_pct_change": 0.2},
    ]
    expected = 'listed more than once: "age", "income"'

    with pytest.raises(ValidationError, match=expected):
        PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(metrics=metrics))

    with pytest.raises(ValidationError, match=expected):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "metrics": metrics})


def test_repeated_strata_rejected():
    strata = [{"field_name": "income"}, {"field_name": "age"}, {"field_name": "income"}, {"field_name": "age"}]

    with pytest.raises(
        ValidationError, match='Each stratum can be listed only once; listed more than once: "age", "income"'
    ):
        PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(strata=strata))


def test_design_spec_metric_request_to_design_spec_metric_keeps_toggle():
    request = DesignSpecMetricRequest(
        field_name="metric1",
        metric_pct_change=0.1,
        metric_type=MetricType.NUMERIC,
        metric_baseline=100.0,
        metric_stddev=15.0,
        available_nonnull_n=900,
        available_n=1000,
        use_one_time_metric=True,
    )

    metric = request.to_design_spec_metric()

    assert metric.use_one_time_metric
    # Eligibility starts unset; only the power check derives it.
    assert not metric.is_one_time_eligible


def test_design_spec_metric_request_rejects_eligibility_flag():
    # Eligibility is response-only: the power check derives it from the data, so requests cannot carry it.
    with pytest.raises(ValidationError, match="is_one_time_eligible"):
        DesignSpecMetricRequest.model_validate({
            "field_name": "metric1",
            "metric_pct_change": 0.1,
            "is_one_time_eligible": True,
        })


def test_one_time_metric_rejected_for_cluster_designs():
    metrics = [_one_time_metric("primary", use_one_time_metric=True)]
    expected = "use_one_time_metric is not supported for cluster-randomized designs"

    with pytest.raises(ValidationError, match=expected):
        PreassignedFrequentistExperimentSpec.model_validate(
            _preassigned_spec_payload(metrics=metrics, cluster_key="school_id")
        )

    with pytest.raises(ValidationError, match=expected):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "cluster_key": "school_id", "metrics": metrics})


def test_one_time_metric_rejected_with_filter_on_same_column():
    metrics = [_one_time_metric("primary", use_one_time_metric=True)]
    filters = [{"field_name": "primary", "relation": "between", "value": [0, 100]}]
    expected = 'Cannot filter on "primary" while use_one_time_metric is set'

    with pytest.raises(ValidationError, match=expected):
        PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(metrics=metrics, filters=filters))

    with pytest.raises(ValidationError, match=expected):
        PowerRequest.model_validate({"table_name": "dwh", "n_arms": 2, "metrics": metrics, "filters": filters})


def test_one_time_metric_allows_filters_on_other_columns_and_filters_without_one_time():
    filters = [{"field_name": "primary", "relation": "between", "value": [0, 100]}]
    # A filter on the primary metric is fine when one-time mode is off...
    PreassignedFrequentistExperimentSpec.model_validate(
        _preassigned_spec_payload(metrics=[_one_time_metric("primary", use_one_time_metric=False)], filters=filters)
    )
    # ...and one-time mode is fine with filters on other columns.
    PreassignedFrequentistExperimentSpec.model_validate(
        _preassigned_spec_payload(
            metrics=[_one_time_metric("primary", use_one_time_metric=True)],
            filters=[{"field_name": "age", "relation": "between", "value": [18, 65]}],
        )
    )


def test_one_time_metric_rejected_for_online_experiments():
    payload = _preassigned_spec_payload(
        experiment_type="freq_online", metrics=[_one_time_metric("primary", use_one_time_metric=True)]
    )

    with pytest.raises(ValidationError, match="use_one_time_metric is only supported for preassigned experiments"):
        OnlineFrequentistExperimentSpec.model_validate(payload)


def _filter_with_n_values(relation: str, n: int) -> dict:
    return {"field_name": "country", "relation": relation, "value": [f"v{i}" for i in range(n)]}


def _power_request_payload(filters: list[dict]) -> dict:
    return {
        "table_name": "dwh",
        "n_arms": 2,
        "metrics": [{"field_name": "metric1", "metric_pct_change": 0.1}],
        "filters": filters,
    }


@pytest.mark.parametrize("relation", ["includes", "excludes"])
def test_filters_accept_max_number_of_values(relation):
    filters = [_filter_with_n_values(relation, MAX_NUMBER_OF_FILTER_VALUES)]

    PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(filters=filters))
    PowerRequest.model_validate(_power_request_payload(filters))


@pytest.mark.parametrize("relation", ["includes", "excludes"])
def test_filters_reject_more_than_max_number_of_values(relation):
    filters = [_filter_with_n_values(relation, MAX_NUMBER_OF_FILTER_VALUES + 1)]
    expected = f"at most {MAX_NUMBER_OF_FILTER_VALUES} values, not {MAX_NUMBER_OF_FILTER_VALUES + 1}"
    with pytest.raises(ValidationError, match=expected):
        PreassignedFrequentistExperimentSpec.model_validate(_preassigned_spec_payload(filters=filters))
    with pytest.raises(ValidationError, match=expected):
        PowerRequest.model_validate(_power_request_payload(filters))


def test_filter_model_itself_allows_more_than_max_number_of_values():
    # Internal participant-ID filters exceed the API limit; see _check_filter_value_counts.
    value = list(range(MAX_NUMBER_OF_FILTER_VALUES + 1))
    assert len(Filter(field_name="id", relation=Relation.INCLUDES, value=value).value) == len(value)
