import datetime as dt
import json
import math
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Literal, NotRequired, Self, TypedDict

import sqlalchemy.sql
from annotated_types import MaxLen, MinLen
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    UrlConstraints,
    field_serializer,
    field_validator,
    model_validator,
)

from xngin.apiserver.common_field_types import FieldName
from xngin.apiserver.exceptions_common import DwhErrorCode, LateValidationError
from xngin.apiserver.limits import (
    DEFAULT_UPDATE_FREQUENCY_HOURS,
    MAX_GCP_SERVICE_ACCOUNT_LEN,
    MAX_LENGTH_OF_CLUSTER_KEY_VALUE,
    MAX_LENGTH_OF_DESCRIPTION_VALUE,
    MAX_LENGTH_OF_NAME_VALUE,
    MAX_LENGTH_OF_PARTICIPANT_ID_VALUE,
    MAX_LENGTH_OF_URL_VALUE,
    MAX_NUMBER_OF_ARMS,
    MAX_NUMBER_OF_CONTEXTS,
    MAX_NUMBER_OF_FIELDS,
    MAX_NUMBER_OF_FILTER_VALUES,
    MAX_NUMBER_OF_FILTERS,
    MAX_NUMBER_OF_POWER_CURVE_POINTS,
)
from xngin.apiserver.routers.common_enums import (
    ContextType,
    ExperimentAnalysisType,
    ExperimentState,
    ExperimentsType,
    LikelihoodTypes,
    MetricPowerAnalysisMessageType,
    MetricType,
    PriorTypes,
    Relation,
    StopAssignmentReason,
)

type StrictInt = Annotated[int | None, Field(strict=True)]
type StrictFloat = Annotated[float | None, Field(strict=True, allow_inf_nan=False)]
type FilterValueTypes = Sequence[StrictInt] | Sequence[StrictFloat] | Sequence[str | None] | Sequence[bool | None]
type PropertyValueTypes = StrictInt | StrictFloat | str | bool | None
type ArmWeight = Annotated[float, Field(gt=0, lt=100, allow_inf_nan=False)]


class ApiBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PaginatedResponse(ApiBaseModel):
    """Base response model for endpoints that return cursor-paginated lists using pagination.py."""

    next_page_token: Annotated[
        str,
        Field(description="Token to retrieve the next page. Empty when no more results."),
    ] = ""


class DwhErrorResponse(ApiBaseModel):
    """Describes an error that occurred while working with a data warehouse."""

    message: Annotated[str, Field(description="A human-readable summary of the error.")]
    code: Annotated[DwhErrorCode, Field(description="A stable, machine-readable category for the error.")]
    hint: Annotated[str | None, Field(description="A suggested next step for resolving the error.")] = None
    hint_command: Annotated[
        str | None, Field(description="A statement for the data warehouse administrator to run, such as a GRANT.")
    ] = None
    dwh_message: Annotated[
        str | None, Field(description="The data warehouse's own error message, when it is safe to show.")
    ] = None
    table_name: Annotated[str | None, Field(description="The table involved in the error, if any.")] = None
    request_id: Annotated[
        str | None, Field(description="An identifier for the request, for correlating it with server logs.")
    ] = None


class DesignSpecMetricBase(ApiBaseModel):
    """Base class for defining a metric to measure in the experiment."""

    field_name: FieldName
    metric_pct_change: Annotated[
        float | None,
        Field(description="Percent change target relative to the metric_baseline."),
    ] = None
    metric_target: Annotated[
        float | None,
        Field(description="Absolute target value = metric_baseline * (1 + metric_pct_change)."),
    ] = None

    # Cluster randomization design parameters (all must be set together, or none).
    icc: Annotated[
        float | None,
        Field(description="Intracluster correlation coefficient for cluster-randomized designs."),
    ] = None
    avg_cluster_size: Annotated[
        float | None,
        Field(description="Average number of participants per cluster."),
    ] = None
    cv: Annotated[
        float | None,
        Field(description="Coefficient of variation in cluster sizes (0 = equal sizes)."),
    ] = None

    # Baseline stats. On responses (DesignSpecMetric) the server fills these in from the dwh; on
    # requests (DesignSpecMetricRequest) they may be supplied to reuse stats from a prior response.
    metric_type: Annotated[MetricType | None, Field(description="Inferred from the data warehouse column type.")] = None
    metric_baseline: Annotated[float | None, Field(description="Mean of the tracked metric.")] = None
    metric_stddev: Annotated[
        float | None,
        Field(
            description=(
                "Standard deviation is set only for MetricType.NUMERIC metrics. Must be set for "
                "numeric metrics when available_n > 0."
            )
        ),
    ] = None
    available_nonnull_n: Annotated[
        int | None,
        Field(
            description=(
                "The number of participants who meet the filtering criteria and have a non-null value for this metric."
            )
        ),
    ] = None
    available_n: Annotated[
        int | None,
        Field(
            description=(
                "The number of participants who meet the filtering criteria, whether or not this metric's "
                "value is NULL. Note: assignments are made from the available_n population. When "
                "available_n is greater than available_nonnull_n, some assigned participants may have a "
                "missing value for this metric."
            )
        ),
    ] = None
    available_n_clusters: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "For cluster-randomized designs, the number of distinct clusters among the available_n "
                "participants. Clusters are sampled from this population, so it is the largest valid "
                "desired_n_clusters. Unset for individually-randomized designs."
            ),
        ),
    ] = None
    use_one_time_metric: Annotated[
        bool,
        Field(
            description=(
                "Enable one-time metric mode: only assign participants with null values for this metric. "
                "Only allowed on the primary (first) metric of an individually-randomized preassigned experiment."
            )
        ),
    ] = False

    @model_validator(mode="after")
    def cluster_fields_check(self) -> Self:
        """Enforce that cluster fields are either all set or all unset."""
        cluster_fields = (self.icc, self.avg_cluster_size, self.cv)
        if any(f is not None for f in cluster_fields) and any(f is None for f in cluster_fields):
            raise ValueError("icc, avg_cluster_size, and cv must all be set together or all be None")
        return self

    @property
    def has_cluster_stats(self) -> bool:
        """True when this metric carries the full set of cluster statistics."""
        return self.icc is not None and self.avg_cluster_size is not None and self.cv is not None

    @model_validator(mode="after")
    def stddev_check(self) -> Self:
        """Enforce that metric_stddev is empty for non-NUMERICs. The frontend handles numerics without a
        stddev (the all-null case)."""
        if self.metric_type is not MetricType.NUMERIC and self.metric_stddev is not None:
            raise ValueError("metric_stddev may only be set for NUMERIC metrics")
        return self


class DesignSpecMetric(DesignSpecMetricBase):
    """Defines a metric to measure in an experiment with its baseline stats.

    Adds the fields only the server can derive from the data, so request and response metrics stay
    separate types (and separate OpenAPI schemas).
    """

    is_one_time_eligible: Annotated[
        bool,
        Field(
            description=(
                "Set by the power check: True if the metric is eligible for one-time mode (it is the primary metric "
                "and its column has both null and non-null values)."
            )
        ),
    ] = False


class DesignSpecMetricRequest(DesignSpecMetricBase):
    """Defines a request to look up baseline stats for a metric to measure in an experiment.

    Baseline stats may optionally be supplied (e.g. copied from a prior power check's
    `MetricPowerAnalysis.metric_spec`), in which case the server reuses them instead of
    re-querying the data warehouse.
    """

    # Override the descriptions from above:
    metric_pct_change: Annotated[
        float | None,
        Field(
            description="The smallest percent change, relative to metric_baseline, that you want to be "
            "able to detect. Cannot be set together with metric_target."
        ),
    ] = None
    metric_target: Annotated[
        float | None,
        Field(
            description="The absolute value you want to be able to detect. Cannot be set together with "
            "metric_pct_change."
        ),
    ] = None

    @model_validator(mode="after")
    def check_has_only_one_of_pct_change_or_target(self) -> Self:
        if self.metric_pct_change is not None and self.metric_target is not None:
            raise ValueError("Cannot set both metric_pct_change and metric_target")
        if self.metric_pct_change is None and self.metric_target is None:
            raise ValueError("Must set one of metric_pct_change or metric_target")
        return self

    @model_validator(mode="after")
    def check_baseline_stats(self) -> Self:
        """Enforce that baseline stats are either all set or all unset, so that a power calculation
        never mixes supplied stats with dwh-derived ones for the same metric."""
        stats_fields = (self.metric_type, self.metric_baseline, self.available_nonnull_n, self.available_n)
        if any(f is not None for f in stats_fields) and any(f is None for f in stats_fields):
            raise ValueError(
                "metric_type, metric_baseline, available_nonnull_n, and available_n must all be set "
                "together or all be None"
            )
        return self

    @property
    def has_baseline_stats(self) -> bool:
        """True when this request carries the baseline stats needed to skip the dwh stats query."""
        return (
            self.metric_type is not None
            and self.metric_baseline is not None
            and self.available_nonnull_n is not None
            and self.available_n is not None
        )

    def to_design_spec_metric(self) -> DesignSpecMetric:
        """Converts a request carrying baseline stats into the equivalent dwh-derived metric."""
        return DesignSpecMetric(
            field_name=self.field_name,
            metric_pct_change=self.metric_pct_change,
            metric_target=self.metric_target,
            use_one_time_metric=self.use_one_time_metric,
            icc=self.icc,
            avg_cluster_size=self.avg_cluster_size,
            cv=self.cv,
            metric_type=self.metric_type,
            metric_baseline=self.metric_baseline,
            metric_stddev=self.metric_stddev,
            available_nonnull_n=self.available_nonnull_n,
            available_n=self.available_n,
            available_n_clusters=self.available_n_clusters,
        )


def _validate_one_time_metric_scope(
    metrics: list[DesignSpecMetricRequest], cluster_key: str | None, filters: list[Filter]
) -> None:
    """One-time mode is only supported for the primary metric of an individually-randomized design.

    It filters to rows where the metric is null. Enabling it on several metrics would AND those filters
    together and drop more rows than any single metric's power check reports, so only the primary metric
    (metrics[0]) may use it. Cluster designs are out of scope: their power math doesn't account for it.
    A user filter on the same column is rejected too: ANDed with the null filter it either does nothing or
    matches nobody, and the resulting "too few participants" error would hide the real cause.
    """
    for metric in metrics[1:]:
        if metric.use_one_time_metric:
            raise ValueError(
                "use_one_time_metric can only be set on the primary metric (the first in the list), "
                f'but it is set on "{metric.field_name}".'
            )
    if cluster_key is not None and metrics[0].use_one_time_metric:
        raise ValueError(
            "use_one_time_metric is not supported for cluster-randomized designs. "
            "Turn off use_one_time_metric or remove cluster_key."
        )
    primary_field_name = metrics[0].field_name
    if metrics[0].use_one_time_metric and any(f.field_name == primary_field_name for f in filters):
        raise ValueError(
            f'Cannot filter on "{primary_field_name}" while use_one_time_metric is set, because one-time mode '
            "already limits participants to those with no value for it. "
            f'Remove the filter on "{primary_field_name}" or turn off use_one_time_metric.'
        )


def _validate_unique_metric_field_names(metrics: list[DesignSpecMetricRequest]) -> None:
    """Ensure each metric's field_name appears only once."""
    counts = Counter(metric.field_name for metric in metrics)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        listed = ", ".join(f'"{name}"' for name in duplicates)
        raise ValueError(f"Each metric can be listed only once; listed more than once: {listed}. Remove the repeats.")


class ParticipantProperty(ApiBaseModel):
    """A single participant property used when applying the experiment's filters.

    All provided values will be compared using the filter criteria defined on the experiment. Omitted values will be
    evaluated as null.
    """

    field_name: Annotated[
        FieldName,
        Field(description="The name of the property. This must match a field_name defined on the experiment."),
    ]
    value: Annotated[PropertyValueTypes, Field(description="The value of the property.")]


class OnlineAssignmentWithFiltersRequest(ApiBaseModel):
    """Request body for callers to supply property values for server-side evaluation of filters participant filters."""

    properties: Annotated[
        list[ParticipantProperty],
        Field(description="Participant properties to match against the experiment's filters."),
    ]


class Context(ApiBaseModel):
    """A context variable that a Contextual Multi-armed Bandit (CMAB) conditions on."""

    context_id: Annotated[
        str | None,
        Field(
            description="Unique identifier for the context. Do not set this when you create a new context.",
            examples=["1"],
        ),
    ] = None
    context_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    context_description: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)] = None
    value_type: Annotated[
        ContextType,
        Field(description="Type of value the context can take.", default=ContextType.BINARY),
    ]


class ContextInput(ApiBaseModel):
    """A single context value supplied at assignment time."""

    context_id: Annotated[
        str,
        Field(
            description="Unique identifier for the context.",
            examples=["1"],
        ),
    ]
    context_value: Annotated[
        float,
        Field(
            description="Value of the context.",
            examples=[2.5],
        ),
    ]


class CMABContextInputRequest(ApiBaseModel):
    """Request body for creating a CMAB assignment or running a CMAB experiment analysis.

    When you submit context values for a CMAB experiment, these rules apply:
    1. Provide one value for every context defined on the experiment.
    2. Each context_input must reference a valid context_id defined on the experiment.
    3. The order does not matter. Values are matched to contexts by context_id, not by position.
    4. context_inputs may be null only when you retrieve an existing assignment.

    Example:
        If an experiment defines contexts with IDs ["ctx_1", "ctx_2"], your request must include
        both context_ids in the context_inputs list, in any order.
    """

    type: Literal["cmab_assignment"] = (
        "cmab_assignment"  # Adding type field to allow for type-discriminated unions in future
    )
    context_inputs: Annotated[
        list[ContextInput] | None,
        Field(
            description="""
            The context values for the assignment, one for each context defined on the experiment.
            Values are matched to contexts by context_id, not by position in the list.
            May be null when you retrieve an existing assignment. Otherwise, valid inputs are required.
            """
        ),
    ]


class Arm(ApiBaseModel):
    """Describes an experiment treatment arm."""

    arm_id: Annotated[
        str | None,
        Field(description="Unique ID of the arm. Leave unset when creating an arm."),
    ] = None
    arm_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    arm_description: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)] = None
    arm_weight: Annotated[
        ArmWeight | None,
        Field(
            description=(
                "Optional weight for this arm, used for unequal allocation. The weight must be greater than 0 "
                "and less than 100. If you set a weight, all arms must have weights, and they must sum to 100."
            )
        ),
    ] = None


class ArmAnalysis(Arm):
    estimate: Annotated[
        float | None,
        Field(
            description=(
                "The estimated treatment effect relative to the baseline arm. For the baseline arm itself, "
                "its mean. None when the baseline arm has no values for this metric, or when this arm's "
                "analysis is not available."
            )
        ),
    ]
    p_value: Annotated[
        float | None,
        Field(
            description=(
                "The p-value indicating statistical significance of the treatment effect. May be None "
                "when the t-statistic is not available, for example when the standard error cannot be computed."
            )
        ),
    ]
    t_stat: Annotated[
        float | None,
        Field(
            description=(
                "The t-statistic from the statistical test. Returned as None when the value is NaN, for "
                "example when the standard error cannot be computed."
            )
        ),
    ]
    std_error: Annotated[
        float | None,
        Field(
            description=(
                "The standard error of the treatment effect estimate. None when this arm's analysis is not "
                "available, when the baseline arm has no values for this metric, or when this arm or the "
                "baseline has fewer than 2 values (fewer than 2 clusters if cluster-randomized)."
            )
        ),
    ]
    ci_lower: Annotated[
        float | None,
        Field(
            description=(
                "Confidence interval lower bound for the regression coefficient estimate. None when this "
                "arm's analysis is not available, when the baseline arm has no values for this metric, or "
                "when this arm or the baseline has fewer than 2 values (fewer than 2 clusters if "
                "cluster-randomized)."
            )
        ),
    ] = None
    ci_upper: Annotated[
        float | None,
        Field(
            description=(
                "Confidence interval upper bound for the regression coefficient estimate. None when this "
                "arm's analysis is not available, when the baseline arm has no values for this metric, or "
                "when this arm or the baseline has fewer than 2 values (fewer than 2 clusters if "
                "cluster-randomized)."
            )
        ),
    ] = None
    mean: Annotated[
        float | None,
        Field(
            description=(
                "The arm's mean value for this metric. Unlike the treatment effect, it is available even "
                "when the baseline arm has no values. None when this arm's analysis is not available."
            )
        ),
    ] = None
    mean_ci_lower: Annotated[
        float | None,
        Field(
            description=(
                "Confidence interval lower bound for the arm's mean. None when this arm's analysis is not "
                "available, or when this arm has fewer than 2 values (fewer than 2 clusters if "
                "cluster-randomized)."
            )
        ),
    ] = None
    mean_ci_upper: Annotated[
        float | None,
        Field(
            description=(
                "Confidence interval upper bound for the arm's mean. None when this arm's analysis is not "
                "available, or when this arm has fewer than 2 values (fewer than 2 clusters if "
                "cluster-randomized)."
            )
        ),
    ] = None
    num_missing_values: Annotated[
        int,
        Field(
            ge=-1,
            description=(
                "The number of participants assigned to this arm with missing values (NaNs) for this "
                "metric. These rows are excluded from the analysis. -1 indicates arm analysis not "
                "available due to all assignments missing outcomes for this metric."
            ),
        ),
    ]
    is_baseline: Annotated[
        bool,
        Field(description="When true, this arm is the baseline/control arm for comparison."),
    ]

    @field_serializer(
        "estimate",
        "mean",
        "t_stat",
        "p_value",
        "std_error",
        "ci_lower",
        "ci_upper",
        "mean_ci_lower",
        "mean_ci_upper",
        when_used="json",
    )
    def serialize_float(self, v: float | None, _info):
        """Serialize floats to None when they are NaN, which becomes null in JSON."""
        if v is None or math.isnan(v):
            return None
        return v


class ArmBandit(Arm):
    """Describes an experiment arm for bandit experiments."""

    # Prior variables
    alpha_init: Annotated[
        float | None,
        Field(
            examples=[None, 1.0],
            description="Initial alpha parameter for the Beta prior.",
        ),
    ] = None
    beta_init: Annotated[
        float | None,
        Field(
            examples=[None, 1.0],
            description="Initial beta parameter for the Beta prior.",
        ),
    ] = None
    mu_init: Annotated[
        float | None,
        Field(
            examples=[None, 0.0],
            description="Initial mean parameter for the Normal prior.",
        ),
    ] = None
    sigma_init: Annotated[
        float | None,
        Field(
            examples=[None, 1.0],
            description="Initial standard deviation parameter for the Normal prior.",
        ),
    ] = None
    alpha: Annotated[
        float | None,
        Field(
            examples=[None, 1.0],
            description="Updated alpha parameter for the Beta prior.",
        ),
    ] = None
    beta: Annotated[
        float | None,
        Field(
            examples=[None, 1.0],
            description="Updated beta parameter for the Beta prior.",
        ),
    ] = None
    mu: Annotated[
        list[float] | None,
        Field(
            examples=[None, [0.0]],
            description="Updated mean vector for the Normal prior.",
        ),
    ] = None
    covariance: Annotated[
        list[list[float]] | None,
        Field(
            examples=[None, [[1.0]]],
            description="Updated covariance matrix for the Normal prior.",
        ),
    ] = None

    @model_validator(mode="after")
    def check_values(self) -> Self:
        """
        Check if the values are unique.
        """
        alpha = self.alpha_init
        beta = self.beta_init
        sigma = self.sigma_init
        if alpha is not None and alpha <= 0:
            raise ValueError("Alpha must be greater than 0.")
        if beta is not None and beta <= 0:
            raise ValueError("Beta must be greater than 0.")
        if sigma is not None and sigma <= 0:
            raise ValueError("Sigma must be greater than 0.")
        return self


class BanditArmAnalysis(ArmBandit):
    """Describes an experiment arm analysis for bandit experiments."""

    prior_pred_mean: Annotated[
        float,
        Field(description="Prior predictive mean for this arm."),
    ]
    prior_pred_stdev: Annotated[
        float,
        Field(description="Prior predictive standard deviation for this arm."),
    ]
    prior_pred_ci_upper: Annotated[
        float,
        Field(description="Prior predictive upper bound of 95% confidence interval for this arm."),
    ]
    prior_pred_ci_lower: Annotated[
        float,
        Field(description="Prior predictive lower bound of 95% confidence interval for this arm."),
    ]

    post_pred_mean: Annotated[
        float,
        Field(description="Posterior predictive mean for this arm."),
    ]
    post_pred_stdev: Annotated[
        float,
        Field(description="Posterior predictive standard deviation for this arm."),
    ]
    post_pred_ci_upper: Annotated[
        float,
        Field(description="Posterior predictive upper bound of 95% confidence interval for this arm."),
    ]
    post_pred_ci_lower: Annotated[
        float,
        Field(description="Posterior predictive lower bound of 95% confidence interval for this arm."),
    ]


class MetricAnalysis(ApiBaseModel):
    """Describes the change in a single metric for each arm of an experiment."""

    metric_name: str
    metric: DesignSpecMetricRequest
    arm_analyses: Annotated[
        list[ArmAnalysis],
        Field(description="The results of the analysis for each arm (coefficient) for this specific metric."),
    ]

    @model_validator(mode="after")
    def validate_single_baseline(self) -> Self:
        """Ensure that if is_baseline is set to True, it is the only baseline arm."""
        baseline_arms = [arm for arm in self.arm_analyses if arm.is_baseline]
        if len(baseline_arms) != 1:
            raise ValueError(
                f"Exactly one arm must be designated as the baseline arm. Found {len(baseline_arms)} baseline arms."
            )
        return self


class FreqExperimentAnalysisResponse(ApiBaseModel):
    """Describes the change if any in metrics targeted by an experiment."""

    type: Literal[ExperimentAnalysisType.FREQ] = ExperimentAnalysisType.FREQ

    experiment_id: Annotated[
        str,
        Field(description="ID of the experiment."),
    ]
    metric_analyses: Annotated[
        list[MetricAnalysis],
        Field(description="Contains one analysis per metric targeted by the experiment."),
    ]
    num_participants: Annotated[
        int,
        Field(
            description=(
                "The number of participants assigned to the experiment across all "
                "arms. Metric outcomes are not guaranteed to be present for all participants."
            )
        ),
    ]
    num_missing_participants: Annotated[
        int | None,
        Field(
            description=(
                "The number of participants assigned to the experiment across all arms that are not found "
                "in the data warehouse when pulling metrics."
            )
        ),
    ] = None
    created_at: Annotated[
        dt.datetime,
        Field(description="The date and time the experiment analysis was created."),
    ]


class BanditExperimentAnalysisResponse(ApiBaseModel):
    """Describes changes in arms for a bandit experiment."""

    type: Literal[ExperimentAnalysisType.BANDIT] = ExperimentAnalysisType.BANDIT

    experiment_id: Annotated[
        str,
        Field(description="ID of the experiment."),
    ]
    arm_analyses: Annotated[
        list[BanditArmAnalysis],
        Field(description="Contains one analysis per metric targeted by the experiment."),
    ]
    n_outcomes: Annotated[
        int,
        Field(description="The number of outcomes observed for this experiment."),
    ]
    fraction_automatically_failed: Annotated[
        float,
        Field(
            description=(
                "The fraction of outcomes that were automatically failed by the system, rather than manually "
                "reported by the user. This is calculated as the number of automatically failed outcomes divided "
                "by the total number of outcomes observed for this experiment."
            )
        ),
    ] = 0.0
    created_at: Annotated[
        dt.datetime,
        Field(description="The date and time the experiment analysis was created."),
    ]
    contexts: Annotated[
        list[float] | None,
        Field(description="The context values used for the analysis, if applicable."),
    ] = None


type ExperimentAnalysisResponse = Annotated[
    FreqExperimentAnalysisResponse | BanditExperimentAnalysisResponse,
    Field(
        discriminator="type",
        description="The type of experiment analysis response.",
    ),
]


class MetricPowerAnalysisMessage(ApiBaseModel):
    """Describes interpretation of power analysis results."""

    type: MetricPowerAnalysisMessageType
    msg: Annotated[
        str,
        Field(description="Main power analysis result stated in human-friendly English."),
    ]
    source_msg: Annotated[
        str,
        Field(
            description=(
                "Power analysis result formatted as a template string with curly-braced {} named placeholders. "
                "Use with the dictionary of values to support localization of messages."
            )
        ),
    ]
    values: dict[str, float | int] | None = None
    high_cluster_variation: bool = False


class MdeCurvePoint(ApiBaseModel):
    """One point of an MDE-vs-sample-size power curve."""

    desired_n: Annotated[
        int,
        Field(
            description=(
                "Sample size in individual participants used for this point. For cluster-randomized "
                "designs this is desired_n_clusters times the metric's avg_cluster_size."
            )
        ),
    ]
    desired_n_clusters: Annotated[
        int | None,
        Field(description="The requested number of clusters for this point. None for individual-randomized requests."),
    ] = None
    pct_change: Annotated[
        float | None,
        Field(
            description=(
                "The minimum detectable effect (MDE) at this sample size, as a percent change relative to "
                "metric_baseline. None when the power calculation fails at this size (e.g. too small to solve)."
            )
        ),
    ] = None


class MetricPowerAnalysis(ApiBaseModel):
    """Describes analysis results of a single metric."""

    # Store the original request+baseline info here
    metric_spec: DesignSpecMetric

    # The initial result of the power calculation
    target_n: Annotated[
        int | None,
        Field(description="Minimum sample size needed to meet the design specs."),
    ] = None

    sufficient_n: Annotated[
        bool | None,
        Field(
            description=(
                "Whether there are enough available participants to sample to reach target_n. "
                "For a cluster-randomized design this is also false when available_n_clusters is set "
                "and fewer clusters exist than the design needs."
            )
        ),
    ] = None

    target_possible: Annotated[
        float | None,
        Field(
            description=(
                "When the sample size is too small to reach the desired metric_target, this is the target "
                "that is possible with the available sample, in the improvement (positive) direction from "
                "the baseline. That sample is the available non-null units, or the available clusters at "
                "this metric's average cluster size when the cluster count is the tighter limit. It is the "
                "absolute counterpart of pct_change_possible. "
                "None when the sample size is large enough to detect the desired change, or (for BINARY "
                "metrics) when no value above the baseline is a large enough change to reach the "
                "requested power."
            )
        ),
    ] = None

    pct_change_possible: Annotated[
        float | None,
        Field(
            description=(
                "When the sample size is too small to reach the desired metric_pct_change, this is the percent "
                "change that is possible with the same sample as target_possible. It is the relative "
                "counterpart of target_possible. None whenever target_possible is None."
            )
        ),
    ] = None

    target_possible_lower: Annotated[
        float | None,
        Field(
            description=(
                "The detectable metric value below the baseline. (target_possible is the metric value above the "
                "baseline.) Both detectable metric values above and below the baseline use the chosen confidence "
                "and power, and are always reported together, regardless of the direction of the requested "
                "change. For numeric metrics, this is the same distance below the baseline as target_possible is "
                "above it. However, for binary metrics, an "
                "increase and a decrease that are equally detectable can sit at different distances from the "
                "baseline. None when the sample size is large enough to detect the desired change, or (for "
                "BINARY metrics) when no value below the baseline is a large enough change to reach the "
                "requested power."
            )
        ),
    ] = None

    pct_change_possible_lower: Annotated[
        float | None,
        Field(
            description=(
                "The relative counterpart of target_possible_lower, as a percent change from the baseline "
                "(negative for a decrease). A value of -0.10 means a 10% decrease. "
                "None whenever target_possible_lower is None."
            )
        ),
    ] = None

    pct_change_with_desired_n: Annotated[
        float | None,
        Field(
            description=(
                "The minimum detectable effect (MDE) achievable for the desired sample size at the chosen "
                "confidence and power, reported in the direction of the requested change (negative when the "
                "requested change is a decrease from the baseline). Present only when design_spec.desired_n or "
                "design_spec.desired_n_clusters is set (frequentist design specs). When desired_n_clusters is "
                "set, the desired sample size is desired_n_clusters times this metric's avg_cluster_size."
            )
        ),
    ] = None

    mde_curve: Annotated[
        list[MdeCurvePoint] | None,
        Field(
            description=(
                "The MDE for each requested sample size, in the same order as design_spec.desired_ns "
                "(or desired_ns_clusters, which takes precedence). Present only when one of those is set. "
                "Each point is computed best-effort: a size where the calculation fails yields a null "
                "pct_change instead of failing the request."
            )
        ),
    ] = None

    msg: Annotated[
        MetricPowerAnalysisMessage | None,
        Field(description="A human-friendly summary of the power analysis results."),
    ] = None

    # Cluster randomization results (None for non-cluster designs)
    num_clusters_total: Annotated[
        int | None,
        Field(description="Total number of clusters needed across all arms."),
    ] = None
    clusters_per_arm: Annotated[
        list[int] | None,
        Field(description="Number of clusters needed for each arm (one entry per arm)."),
    ] = None
    n_per_arm: Annotated[
        list[int] | None,
        Field(description="Number of participants for each arm (one entry per arm)."),
    ] = None
    design_effect: Annotated[
        float | None,
        Field(description="Design effect (DEFF), the clustering penalty multiplier."),
    ] = None
    effective_sample_size: Annotated[
        int | None,
        Field(description="Effective sample size accounting for clustering (total_n / DEFF)."),
    ] = None


class Filter(ApiBaseModel):
    """Defines criteria for filtering rows by value.

    ### Examples

    | Relation | Value             | Logical result                                    |
    |----------|-------------------|---------------------------------------------------|
    | INCLUDES | [None]            | Match when `x IS NULL`                            |
    | INCLUDES | ["a"]             | Match when `x IN ("a")`                           |
    | INCLUDES | ["a", None]       | Match when `x IS NULL OR x IN ("a")`              |
    | INCLUDES | ["a", "b"]        | Match when `x IN ("a", "b")`                      |
    | EXCLUDES | [None]            | Match `x IS NOT NULL`                             |
    | EXCLUDES | ["a", None]       | Match `x IS NOT NULL AND x NOT IN ("a")`          |
    | EXCLUDES | ["a", "b"]        | Match `x IS NULL OR (x NOT IN ("a", "b"))`        |
    | BETWEEN  | [20, 30]          | Match `20 <= x <= 30`                             |
    | BETWEEN  | [20, 30, None]    | Match `20 <= x <= 30` or `x IS NULL`              |
    | BETWEEN  | [None, 30]        | Match `x <= 30`                                   |
    | BETWEEN  | [20, None]        | Match `x >= 20`                                   |
    | BETWEEN  | [None, 30, None]  | Match `x <= 30` or `x IS NULL`                    |

    String comparisons are case-sensitive.

    ### BETWEEN ranges

    BETWEEN applies to numeric, DATE, DATETIME and TIMESTAMP fields. Both bounds are inclusive.

    The value has 2 or 3 items:
    - The first 2 items are the lower and upper bounds. Either bound can be None for an open-ended range, but not both.
    - An optional 3rd item, which must be None, also matches null values.

    Without the 3rd item, null values never match.

    ### Handling of DATE, DATETIME and TIMESTAMP values

    DATE, DATETIME or TIMESTAMP-type columns support INCLUDES/EXCLUDES/BETWEEN, similar to numerics.

    Values must be expressed as ISO8601 datetime strings compatible with Python's datetime.fromisoformat()
    (https://docs.python.org/3/library/datetime.html#dt.datetime.fromisoformat).

    If a timezone is provided, it must be UTC.
    """

    field_name: FieldName
    relation: Relation
    value: FilterValueTypes

    @classmethod
    def cast_participant_id(cls, pid: str, column_type: sqlalchemy.sql.sqltypes.TypeEngine) -> int | uuid.UUID | str:
        """Casts a participant ID string to an appropriate type based on the column type.

        Only supports INTEGER, BIGINT, UUID and STRING types as defined in DataType.supported_participant_id_types().
        """
        if isinstance(
            column_type,
            sqlalchemy.sql.sqltypes.Integer | sqlalchemy.sql.sqltypes.BigInteger,
        ):
            return int(pid)
        if isinstance(column_type, sqlalchemy.sql.sqltypes.UUID | sqlalchemy.sql.sqltypes.String):
            return pid
        raise LateValidationError(f"Unsupported participant ID type: {column_type}")

    @model_validator(mode="after")
    def ensure_value(self) -> Filter:
        """Ensures that the `value` field is an unambiguous filter and correct for the relation.

        Note this happens /after/ Pydantic does its type coercion, so we control some of the
        built-in type coercion using the strict=True annotations on the value field. There
        are probably some bugs in this.
        """
        if self.relation == Relation.BETWEEN:
            # We allow for up to 3 values to support the special case of including null,
            # as indicated by a 3rd value of None. Any other 3rd value is invalid.
            if not 2 <= len(self.value) <= 3:
                raise ValueError("BETWEEN relation requires exactly 2 or 3 values")
            left, right, *rest = self.value
            if (left, right) == (None, None):
                raise ValueError("BETWEEN relation can have at most one None value for its extents")
            if left is not None and right is not None and type(left) is not type(right):
                raise ValueError("BETWEEN relation requires values to be of the same type")
            if rest and rest[0] is not None:
                raise ValueError("BETWEEN relation 3rd value can only be None if present")
        elif not self.value:
            raise ValueError("value must be a non-empty list")

        return self

    @model_validator(mode="after")
    def ensure_sane_bool_list(self) -> Filter:
        """Ensures that the `value` field does not include redundant or nonsensical items."""
        n_values = len(self.value)
        # First check if we're dealing with a list of more than one boolean:
        if n_values > 1 and all([v is None or isinstance(v, bool) for v in self.value]):
            # First two technically would also catch non-bool [None, None]
            if self.relation == Relation.BETWEEN:
                raise ValueError("Values do not support BETWEEN.")
            if n_values != len(set(self.value)):
                raise ValueError("Duplicate values detected.")
            if n_values == 3 and self.relation == Relation.INCLUDES:
                raise ValueError("Boolean filter allows all possible values.")
            if n_values == 3 and self.relation == Relation.EXCLUDES:
                raise ValueError("Boolean filter rejects all possible values.")

        return self


def _check_filter_value_counts(filters: list[Filter]) -> list[Filter]:
    # Not enforced on Filter itself: participant_metrics_queries builds Filters internally with up to
    # PARTICIPANT_BATCH_SIZE participant IDs.
    for filter_ in filters:
        if len(filter_.value) > MAX_NUMBER_OF_FILTER_VALUES:
            raise ValueError(
                f"Filter on {filter_.field_name!r} can have at most {MAX_NUMBER_OF_FILTER_VALUES} values, "
                f"not {len(filter_.value)}"
            )
    return filters


class Stratum(ApiBaseModel):
    """Describes a variable used for stratification."""

    field_name: FieldName


# -- Experiment Design Specification --

ConstrainedUrl = Annotated[HttpUrl, UrlConstraints(max_length=MAX_LENGTH_OF_URL_VALUE, host_required=True)]


class BaseDesignSpec(ApiBaseModel):
    """Experiment design metadata and target metrics common to all experiment types."""

    experiment_type: Annotated[
        ExperimentsType,
        Field(
            description="This type determines how we do assignment and analyses.",
        ),
    ]

    experiment_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    description: Annotated[str, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)]
    design_url: Annotated[
        ConstrainedUrl | None,
        Field(description="Optional URL to a more detailed experiment design doc."),
    ] = None

    start_date: AwareDatetime
    end_date: AwareDatetime

    # arms (at least two)
    arms: Annotated[Sequence[Arm], Field(..., min_length=2, max_length=MAX_NUMBER_OF_ARMS)]

    @model_validator(mode="after")
    def ensure_end_date_not_before_start_date(self) -> BaseDesignSpec:
        """Matches the experiments table's ck_experiments_end_not_before_start constraint."""
        if self.end_date < self.start_date:
            raise ValueError("end_date must not be before start_date.")
        return self

    def ids_are_present(self) -> bool:
        """True if any IDs are present."""
        return any(arm.arm_id is not None for arm in self.arms)

    def get_validated_arm_weights(self) -> list[float] | None:
        """If weights exist, validate they match the number of arms and sum to 100 before returning."""
        arm_weights = [arm.arm_weight for arm in self.arms if arm.arm_weight is not None]

        if len(arm_weights) == 0:
            return None

        if len(arm_weights) != len(self.arms):
            raise ValueError(f"Number of arm weights ({len(arm_weights)}) must match number of arms ({len(self.arms)})")

        # Check that weights sum to 100 (tolerance aligned with stochatreat's own check)
        total = sum(arm_weights)
        if not math.isclose(total, 100.0, rel_tol=1e-9):
            raise ValueError(f"arm_weights must sum to 100, got {total}")

        return arm_weights

    @model_validator(mode="after")
    def validate_arm_weights(self) -> Self:
        _ = self.get_validated_arm_weights()
        return self


class BaseFrequentistDesignSpec(BaseDesignSpec):
    """Experiment design parameters for frequentist experiments."""

    table_name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description="Data source table used to resolve participant field metadata.",
        ),
    ]
    primary_key: Annotated[
        FieldName,
        Field(description="Column name in table_name that uniquely identifies each participant."),
    ]

    # Frequentist config params
    strata: Annotated[
        list[Stratum],
        Field(
            description="Optional fields to use for stratified assignment.",
            max_length=MAX_NUMBER_OF_FIELDS,
        ),
    ]

    metrics: Annotated[
        list[DesignSpecMetricRequest],
        Field(
            ...,
            description="Primary and optional secondary metrics to target.",
            min_length=1,
            max_length=MAX_NUMBER_OF_FIELDS,
        ),
    ]

    filters: Annotated[
        list[Filter],
        Field(
            description=(
                "Optional filters that narrow the eligible audience to the participants you want in the experiment."
            ),
            max_length=MAX_NUMBER_OF_FILTERS,
        ),
        AfterValidator(_check_filter_value_counts),
    ]

    desired_n: Annotated[
        int | None,
        Field(
            default=None,
            ge=0,
            description="Desired number of individual participants. "
            "Required when creating individual-randomized preassigned experiments. "
            "For cluster-randomized preassigned experiment creation, use desired_n_clusters to control sampling; "
            "desired_n remains available for power calculations but is superseded by desired_n_clusters when both "
            "are set. "
            "When set, the power check also returns the minimum detectable effect for this size, "
            "along with the minimum sample size.",
        ),
    ] = None

    desired_ns: Annotated[
        list[Annotated[int, Field(ge=1)]] | None,
        Field(
            default=None,
            max_length=MAX_NUMBER_OF_POWER_CURVE_POINTS,
            description="Optional list of desired individual participant sample sizes. The power check returns "
            "the minimum detectable effect for each size (MetricPowerAnalysis.mde_curve), letting clients plot "
            "an MDE-vs-sample-size power curve from a single request. Superseded by desired_ns_clusters when "
            "both are set. Ignored when creating an experiment.",
        ),
    ] = None

    # stat parameters
    power: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="The chance of detecting a real effect when one truly exists (1 - the false negative rate).",
        ),
    ] = 0.8
    alpha: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="The chance of a false positive: concluding there is an effect when there is none.",
        ),
    ] = 0.05
    fstat_thresh: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description=(
                "The p-value threshold for the balance check. When the balance check's p-value is above "
                'this threshold, we treat the assignment as "balanced".'
            ),
        ),
    ] = 0.6

    @field_serializer("start_date", "end_date", when_used="json")
    def serialize_dt(self, value: dt.datetime, _info):
        """Convert dates to iso strings in model_dump_json()/model_dump(mode='json')"""
        return value.isoformat()

    @field_validator("metrics")
    @classmethod
    def validate_unique_metrics(cls, v: list[DesignSpecMetricRequest]) -> list[DesignSpecMetricRequest]:
        _validate_unique_metric_field_names(v)
        return v

    @model_validator(mode="after")
    def validate_strata(self) -> Self:
        """Rejects strata that use the primary key or repeat a field."""
        if any(stratum.field_name == self.primary_key for stratum in self.strata):
            raise ValueError(f"Primary key {self.primary_key} cannot be used in strata.")
        counts = Counter(stratum.field_name for stratum in self.strata)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            listed = ", ".join(f'"{name}"' for name in duplicates)
            raise ValueError(
                f"Each stratum can be listed only once; listed more than once: {listed}. Remove the repeats."
            )
        return self


class BaseBanditExperimentSpec(BaseDesignSpec):
    """Experiment design parameters for bandit experiments."""

    # Type-narrowing to ArmBandit for type checking, to ensure bandit arms are the correct subtype.
    arms: Annotated[Sequence[ArmBandit], Field(..., min_length=2, max_length=MAX_NUMBER_OF_ARMS)]
    contexts: Annotated[
        list[Context] | None,
        Field(
            description=(
                "Optional list of contexts that can be used to condition the assignment. "
                "Required for Contextual Multi-armed Bandit (CMAB) experiments."
            ),
            max_length=MAX_NUMBER_OF_FIELDS,
        ),
    ] = None

    # Experiment config
    prior_type: Annotated[
        PriorTypes,
        Field(
            description="The type of prior distribution for the arms.",
            default=PriorTypes.BETA,
        ),
    ]
    reward_type: Annotated[
        LikelihoodTypes,
        Field(
            description="The type of outcome observed from the experiment.",
            default=LikelihoodTypes.BERNOULLI,
        ),
    ]
    enable_autofail: Annotated[
        bool,
        Field(
            description=(
                "When true, Evidential records a failure for participants whose outcome does not "
                "arrive (via either push or pull) within a specified time window."
            ),
        ),
    ] = False
    autofail_window: Annotated[
        int,
        Field(
            description=(
                "The time window in hours after which a participant is considered to have failed if "
                "no outcome arrives (via either push or pull). Default is 24 hours. "
                "Required if enable_autofail is true."
            ),
            ge=1,
        ),
    ] = 24
    autofail_outcome_value: Annotated[
        float,
        Field(
            description=(
                "The outcome value to assign to participants who are automatically failed. "
                "Required if enable_autofail is true."
            ),
        ),
    ] = 0.0
    update_frequency_hours: Annotated[
        int,
        Field(
            description=(
                "How often, in hours, Evidential updates the arms' parameters from all outcomes recorded so far. "
                "Outcomes are stored as they arrive and take effect at the next update. "
                f"Default is {DEFAULT_UPDATE_FREQUENCY_HOURS} hours."
            ),
            ge=1,
        ),
    ] = DEFAULT_UPDATE_FREQUENCY_HOURS

    @model_validator(mode="after")
    def check_arm_missing_params(self) -> Self:
        """
        Check if the arm reward type is same as the experiment reward type.
        """

        prior_type = self.prior_type
        arms = self.arms
        arm_weights = self.get_validated_arm_weights()

        if not arm_weights:
            prior_params = {
                PriorTypes.BETA: ("alpha_init", "beta_init"),
                PriorTypes.NORMAL: ("mu_init", "sigma_init"),
            }

            if prior_type not in prior_params:
                raise ValueError(
                    f"Unsupported prior type: {prior_type}. Supported types are: {', '.join(prior_params.keys())}."
                )

            for arm in arms:
                arm_dict = arm.model_dump()
                missing_params = []
                for param in prior_params[prior_type]:
                    if param not in arm_dict or arm_dict[param] is None:
                        missing_params.append(param)

                if missing_params:
                    val = prior_type.value
                    raise ValueError(f"{val} prior needs {','.join(missing_params)}.")
        return self

    @model_validator(mode="after")
    def check_prior_reward_type_combo(self) -> Self:
        """
        Validate that the prior and reward type combination is allowed.
        """
        if self.prior_type == PriorTypes.BETA:
            if not self.reward_type == LikelihoodTypes.BERNOULLI:
                raise ValueError("Beta prior can only be used with binary-valued rewards.")
            if self.experiment_type not in {ExperimentsType.MAB_ONLINE, ExperimentsType.MAB_ONLINE_DWH}:
                raise ValueError(f"Experiments of type {self.experiment_type} can only use Gaussian priors.")

        return self

    @model_validator(mode="after")
    def check_contexts(self) -> Self:
        """
        Validate that the contexts inputs are valid.
        """
        if self.experiment_type == ExperimentsType.CMAB_ONLINE and not self.contexts:
            raise ValueError("Contextual MAB experiments require at least one context.")
        if self.experiment_type != ExperimentsType.CMAB_ONLINE and self.contexts:
            raise ValueError("Contexts are only applicable for contextual MAB experiments.")
        return self

    @model_validator(mode="after")
    def check_autofail_params(self) -> Self:
        """
        Validate that the autofail parameters are valid.
        """
        if (
            self.experiment_type not in {ExperimentsType.MAB_ONLINE, ExperimentsType.CMAB_ONLINE}
            and self.enable_autofail
        ):
            raise ValueError(f"Autofail is not supported for {self.experiment_type} experiments.")
        if (
            self.enable_autofail
            and self.reward_type == LikelihoodTypes.BERNOULLI
            and self.autofail_outcome_value not in {0.0, 1.0}
        ):
            raise ValueError("Autofail outcome value must be 0.0 or 1.0 for binary-valued outcomes.")
        return self


def _validate_cluster_sizing_requires_cluster_key(
    cluster_key: str | None,
    desired_n_clusters: int | None,
    desired_ns_clusters: Sequence[int] | None,
    metrics: list[DesignSpecMetricRequest],
) -> None:
    """Validates that cluster-sizing parameters are only set when cluster_key is set."""
    if cluster_key is None and desired_n_clusters is not None:
        raise ValueError("desired_n_clusters can only be set when cluster_key is set.")
    if cluster_key is None and desired_ns_clusters is not None:
        raise ValueError("desired_ns_clusters can only be set when cluster_key is set.")
    if cluster_key is None and any(m.available_n_clusters is not None for m in metrics):
        raise ValueError("available_n_clusters can only be set when cluster_key is set.")


class PreassignedFrequentistExperimentSpec(BaseFrequentistDesignSpec):
    """Describes a Preassigned A/B experiment.

    Preassigned experiments create participants from existing users and assign them to arms when the experiment is
    created. Outcomes use the pull integration: Evidential reads them from your data source when it takes a snapshot.
    """

    experiment_type: Literal[ExperimentsType.FREQ_PREASSIGNED] = ExperimentsType.FREQ_PREASSIGNED

    cluster_key: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Column name in table_name that identifies clusters for a cluster-randomized design. "
                "When set, per-metric icc, avg_cluster_size, and cv are either supplied on each "
                "metric or computed from this column at power_check time. "
                "When None, the design is assumed to be individual-randomized."
            ),
        ),
    ] = None
    desired_n_clusters: Annotated[
        int | None,
        Field(
            default=None,
            ge=1,
            description=(
                "Desired number of clusters to sample when creating a cluster-randomized preassigned experiment. "
                "Required and only valid when cluster_key is set. "
                "All eligible participants in each sampled cluster are included. "
                "In power checks, the minimum detectable effect is computed for this many clusters, converted to a "
                "per-metric sample size using each metric's avg_cluster_size; takes precedence over desired_n."
            ),
        ),
    ] = None
    desired_ns_clusters: Annotated[
        list[Annotated[int, Field(ge=1)]] | None,
        Field(
            default=None,
            max_length=MAX_NUMBER_OF_POWER_CURVE_POINTS,
            description=(
                "Optional list of desired cluster counts. Only valid when cluster_key is set. The power check "
                "returns the minimum detectable effect for each count (MetricPowerAnalysis.mde_curve), converted "
                "to a per-metric sample size using each metric's avg_cluster_size; takes precedence over "
                "desired_ns. Ignored when creating an experiment."
            ),
        ),
    ] = None

    @model_validator(mode="after")
    def validate_cluster_randomization(self) -> Self:
        if self.cluster_key is not None and self.strata:
            raise ValueError("Cluster-randomized frequentist designs cannot also set strata.")
        _validate_cluster_sizing_requires_cluster_key(
            self.cluster_key, self.desired_n_clusters, self.desired_ns_clusters, self.metrics
        )
        return self

    @model_validator(mode="after")
    def validate_one_time_metric_scope(self) -> Self:
        _validate_one_time_metric_scope(self.metrics, self.cluster_key, self.filters)
        return self


class OnlineFrequentistExperimentSpec(BaseFrequentistDesignSpec):
    """Describes an Online A/B experiment.

    Online experiments assign participants to arms in response to API calls from your application, in real time.
    Outcomes use the pull integration: Evidential reads them from your data source when it takes a snapshot.
    """

    experiment_type: Literal[ExperimentsType.FREQ_ONLINE] = ExperimentsType.FREQ_ONLINE

    @model_validator(mode="after")
    def validate_no_one_time_metric(self) -> Self:
        """One-time mode filters the pool at creation time, which only preassigned experiments have."""
        if any(metric.use_one_time_metric for metric in self.metrics):
            raise ValueError(
                "use_one_time_metric is only supported for preassigned experiments. "
                "Turn off use_one_time_metric for online experiments."
            )
        return self


class MABExperimentSpec(BaseBanditExperimentSpec):
    """Describes a Multi-armed Bandit (MAB) experiment.

    Multi-armed Bandit experiments assign participants to arms in response to API calls from your application, in real
    time. Outcomes use the push integration: your application reports each one to the outcome endpoint.
    """

    experiment_type: Literal[ExperimentsType.MAB_ONLINE] = ExperimentsType.MAB_ONLINE


class MABDwhExperimentSpec(BaseBanditExperimentSpec):
    """Use this type for a MAB experiment whose outcome (target) column is bound at design time to
    a column in a connected data warehouse table.

    The server resolves the target column's data type from the DWH at experiment-create time and
    persists it on the experiment. Outcomes use the pull integration: Evidential reads the target
    column from the DWH and type-checks each value against that stored type. The outcome endpoint
    rejects this experiment type."""

    experiment_type: Literal[ExperimentsType.MAB_ONLINE_DWH] = ExperimentsType.MAB_ONLINE_DWH

    table_name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description="Datasource table used to resolve target field metadata.",
        ),
    ]
    primary_key: Annotated[
        FieldName,
        Field(description="Column name in table_name that uniquely identifies each participant."),
    ]
    target_field_name: Annotated[
        FieldName,
        Field(
            description=(
                "Column name in table_name whose values this bandit optimises. "
                "Its data type is resolved from the DWH at create-time and used to validate "
                "subsequent outcome reports."
            ),
        ),
    ]

    @model_validator(mode="after")
    def check_primary_key_and_target_differ(self) -> Self:
        if self.primary_key == self.target_field_name:
            raise ValueError("primary_key and target_field_name must refer to different columns")
        return self


class CMABExperimentSpec(BaseBanditExperimentSpec):
    """Describes a Contextual Multi-armed Bandit (CMAB) experiment.

    Contextual Multi-armed Bandit experiments assign participants to arms in response to API calls from your
    application, in real time. Outcomes use the push integration: your application reports each one to the outcome
    endpoint.
    """

    experiment_type: Literal[ExperimentsType.CMAB_ONLINE] = ExperimentsType.CMAB_ONLINE


type AnyFrequentistDesignSpec = Annotated[
    PreassignedFrequentistExperimentSpec | OnlineFrequentistExperimentSpec,
    Field(
        discriminator="experiment_type",
        description="The specific type of frequentist experiment design.",
    ),
]

type AnyBanditDesignSpec = Annotated[
    MABExperimentSpec | MABDwhExperimentSpec | CMABExperimentSpec,
    Field(
        discriminator="experiment_type",
        description="The specific type of bandit experiment design.",
    ),
]

type DesignSpec = Annotated[
    AnyFrequentistDesignSpec | AnyBanditDesignSpec,
    Field(
        discriminator="experiment_type",
        description="The type of assignment and experiment design.",
    ),
]


class PowerRequest(ApiBaseModel):
    table_name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description="Data source table the baseline metric statistics are computed from.",
        ),
    ]
    cluster_key: Annotated[
        str | None,
        Field(
            description=(
                "Column name in table_name that identifies clusters for a cluster-randomized design. "
                "When set, per-metric icc, avg_cluster_size, and cv are either supplied on each metric "
                "or computed from this column. "
                "When None, the design is assumed to be individual-randomized."
            ),
        ),
    ] = None
    metrics: Annotated[
        list[DesignSpecMetricRequest],
        Field(
            description="Primary and optional secondary metrics to target.",
            min_length=1,
            max_length=MAX_NUMBER_OF_FIELDS,
        ),
    ]
    filters: Annotated[
        list[Filter],
        Field(
            description=(
                "Optional filters that narrow the audience the baseline statistics are computed over, "
                "matching the participants you want in the experiment."
            ),
            max_length=MAX_NUMBER_OF_FILTERS,
        ),
        AfterValidator(_check_filter_value_counts),
    ] = []
    n_arms: Annotated[
        int,
        Field(
            ge=2,
            le=MAX_NUMBER_OF_ARMS,
            description="Number of arms in the design, counting the control arm.",
        ),
    ]
    arm_weights: Annotated[
        list[ArmWeight] | None,
        Field(
            description=(
                "Optional weights for unequal allocation, one per arm and ordered to match n_arms, "
                "where the first weight is the control arm. Each weight must be greater than 0 and "
                "less than 100, and all weights must sum to 100. Leave unset for an equal split."
            ),
        ),
    ] = None
    power: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="The chance of detecting a real effect when one truly exists (1 - the false negative rate).",
        ),
    ] = 0.8
    alpha: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="The chance of a false positive: concluding there is an effect when there is none.",
        ),
    ] = 0.05
    desired_n: Annotated[
        int | None,
        Field(
            ge=0,
            description=(
                "Desired number of individual participants. When set, the power check also returns the "
                "minimum detectable effect for this size, along with the minimum sample size. "
                "Superseded by desired_n_clusters when both are set."
            ),
        ),
    ] = None
    desired_n_clusters: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "Desired number of clusters for a cluster-randomized design. "
                "Only valid when cluster_key is set. "
                "The minimum detectable effect is computed for this many clusters, converted to a "
                "per-metric sample size using each metric's avg_cluster_size; takes precedence over desired_n."
            ),
        ),
    ] = None
    desired_ns: Annotated[
        list[int] | None,
        Field(
            description=(
                "Optional list of desired individual participant sample sizes. When set, returns MDE curve: "
                "the minimum detectable effect for each requested sample size. "
                "Superseded by desired_ns_clusters when both are set."
            ),
        ),
    ] = None
    desired_ns_clusters: Annotated[
        list[int] | None,
        Field(
            description=(
                "Optional list of desired cluster counts for a cluster-randomized design. "
                "Only valid when cluster_key is set. "
                "Returns MDE curve for each cluster count; takes precedence over desired_ns."
            ),
        ),
    ] = None

    @field_validator("metrics")
    @classmethod
    def validate_unique_metrics(cls, v: list[DesignSpecMetricRequest]) -> list[DesignSpecMetricRequest]:
        _validate_unique_metric_field_names(v)
        return v

    @model_validator(mode="after")
    def validate_cluster_randomization(self) -> Self:
        """Mirrors PreassignedFrequentistExperimentSpec: cluster sizing needs a cluster key.

        The strata rule from that spec does not apply here, since a power request has no strata.
        """
        _validate_cluster_sizing_requires_cluster_key(
            self.cluster_key, self.desired_n_clusters, self.desired_ns_clusters, self.metrics
        )
        return self

    @model_validator(mode="after")
    def validate_one_time_metric_scope(self) -> Self:
        _validate_one_time_metric_scope(self.metrics, self.cluster_key, self.filters)
        return self

    @model_validator(mode="after")
    def validate_arm_weights(self) -> Self:
        """If arm_weights exist, validate that the length matches n_arms and weights sum to 100 before returning."""
        if self.arm_weights is None:
            return self

        if len(self.arm_weights) != self.n_arms:
            raise ValueError(
                f"Number of arm weights ({len(self.arm_weights)}) must match number of arms ({self.n_arms})"
            )

        # Check that weights sum to 100 (tolerance aligned with stochatreat's own check).
        total = sum(self.arm_weights)
        if not math.isclose(total, 100.0, rel_tol=1e-9):
            raise ValueError(f"arm_weights must sum to 100, got {total}")

        return self


class PowerResponse(ApiBaseModel):
    analyses: Annotated[list[MetricPowerAnalysis], Field(max_length=MAX_NUMBER_OF_FIELDS)]


class StrataTypedDict(TypedDict):
    """Strata as a TypedDict to avoid Pydantic model work on hot paths.

    TypedDict provides some type safety without a runtime cost.
    """

    field_name: str
    strata_value: str | None


class Strata(ApiBaseModel):
    """Describes stratification for an experiment participant."""

    field_name: FieldName
    # TODO(roboton): Add in strata type, update tests to reflect this field, should be derived
    # from data warehouse.
    # strata_type: Optional[StrataType]
    strata_value: str | None = None


class AssignmentTypedDict(TypedDict):
    """Assignment as a TypedDict to avoid Pydantic model work on hot paths.

    TypedDict provides some type safety without a runtime cost.
    """

    arm_id: str
    participant_id: str
    cluster_key: NotRequired[str | None]
    arm_name: str
    created_at: NotRequired[str | None]
    strata: NotRequired[list[StrataTypedDict] | None]
    observed_at: NotRequired[str | None]
    outcome: NotRequired[float | None]
    autofailed_outcome: NotRequired[bool | None]
    context_values: NotRequired[list[float] | None]


class Assignment(ApiBaseModel):
    """Base class for treatment assignment in experiments."""

    # this references the field marked is_unique_id == TRUE in the configuration spreadsheet
    arm_id: Annotated[
        str,
        Field(description="ID of the arm this participant was assigned to. Same as Arm.arm_id."),
    ]
    participant_id: Annotated[
        str,
        Field(
            description=(
                "Unique identifier for the participant. This is the primary key for the participant "
                "in the data warehouse."
            ),
            max_length=MAX_LENGTH_OF_PARTICIPANT_ID_VALUE,
        ),
    ]
    cluster_key: Annotated[
        str | None,
        Field(
            description=(
                "Cluster identifier for this participant. Present for cluster-randomized preassigned experiments."
            ),
            max_length=MAX_LENGTH_OF_CLUSTER_KEY_VALUE,
        ),
    ] = None
    arm_name: Annotated[
        str,
        Field(
            description="The arm this participant was assigned to. Same as Arm.arm_name.",
            max_length=MAX_LENGTH_OF_NAME_VALUE,
        ),
    ]
    created_at: Annotated[
        dt.datetime | None,
        Field(description="The date and time the assignment was created."),
    ] = None

    # -- Frequentist-specific fields --
    strata: Annotated[
        list[Strata] | None,
        Field(
            description=(
                "List of properties and their values for this participant used for stratification or "
                "tracking metrics. If stratification is not used, this will be None."
            ),
            max_length=MAX_NUMBER_OF_FIELDS,
        ),
    ] = None

    # -- Bandit-specific fields --
    observed_at: Annotated[
        dt.datetime | None,
        Field(description="The date and time the outcome was recorded."),
    ] = None

    outcome: Annotated[float | None, Field(description="The observed outcome for this assignment.")] = None
    autofailed_outcome: Annotated[
        bool | None,
        Field(
            description=(
                "Whether Evidential failed this outcome automatically (true) or a real outcome was "
                "observed (false). Null if no outcome was recorded."
            )
        ),
    ] = None

    context_values: Annotated[
        list[float] | None,
        Field(
            description="List of context values for this assignment. If no contexts are used, this will be None.",
            max_length=MAX_NUMBER_OF_CONTEXTS,
        ),
    ] = None


class BalanceCheck(ApiBaseModel):
    """Describes balance test results for treatment assignment."""

    f_statistic: Annotated[
        float,
        Field(description="F-statistic testing the overall significance of the model predicting treatment assignment."),
    ]
    numerator_df: Annotated[
        int,
        Field(
            description="The numerator degrees of freedom for the f-statistic related to number of dependent variables."
        ),
    ]
    denominator_df: Annotated[
        int,
        Field(description="Denominator degrees of freedom related to the number of observations."),
    ]
    p_value: Annotated[
        float,
        Field(
            description=(
                "Probability of observing these data if the strata do not predict treatment assignment. "
                "A high value means the randomization is balanced."
            )
        ),
    ]
    balance_ok: Annotated[
        bool,
        Field(
            description=(
                "Whether the p-value for our observed f_statistic is greater than the f-stat threshold "
                "specified in our design specification. (See DesignSpec.fstat_thresh)"
            )
        ),
    ]


class ArmSize(ApiBaseModel):
    """Describes the number of participants assigned to each arm."""

    arm: Arm
    size: int = 0
    cluster_count: Annotated[
        int | None,
        Field(description="The number of clusters assigned to this arm. Set only on cluster-randomized experiments."),
    ] = None


class CreateExperimentRequest(ApiBaseModel):
    design_spec: DesignSpec
    power_analyses: PowerResponse | None = None
    webhooks: Annotated[
        list[str],
        Field(
            description=(
                "List of webhook IDs to associate with this experiment. When the experiment is committed, "
                "these webhooks will be triggered with experiment details. Must contain unique values."
            ),
        ),
    ] = []

    @field_validator("webhooks")
    @classmethod
    def validate_unique_webhooks(cls, v: list[str]) -> list[str]:
        """Ensure all webhook IDs are unique."""
        if len(v) != len(set(v)):
            raise ValueError("Webhook IDs must be unique")
        return v

    @model_validator(mode="after")
    def validate_preassigned_creation_sample_size(self) -> Self:
        """Desired sample-size fields are required at experiment creation for preassigned experiments."""
        design_spec = self.design_spec
        if not isinstance(design_spec, PreassignedFrequentistExperimentSpec):
            return self
        if design_spec.cluster_key is not None and design_spec.desired_n_clusters is None:
            raise ValueError("Cluster-randomized preassigned experiments must set desired_n_clusters.")
        if design_spec.cluster_key is None and design_spec.desired_n is None:
            raise ValueError("Individual-randomized preassigned experiments must set desired_n.")
        return self


class AssignSummary(ApiBaseModel):
    """Key pieces of an AssignResponse without the assignments."""

    balance_check: Annotated[
        BalanceCheck | None,
        Field(description="Balance test results if available. Online experiments do not have balance checks."),
    ] = None
    sample_size: Annotated[int, Field(description="The number of participants across all arms in total.")]
    arm_sizes: Annotated[
        list[ArmSize] | None,
        Field(
            description="For each arm, the number of participants (and optionally clusters) assigned.",
            max_length=MAX_NUMBER_OF_ARMS,
        ),
    ] = None


type Impact = Literal["high", "medium", "low", "negative", "unclear", ""]


class ExperimentConfig(ApiBaseModel):
    """Representation of our stored Experiment information."""

    experiment_id: Annotated[str, Field(description="Server-generated ID of the experiment.")]
    datasource_id: str
    spreadsheet_full_url: Annotated[
        str | None,
        Field(description="Full URL of the datasource spreadsheet, including the launched experiment's outcomes tab."),
    ] = None
    state: Annotated[ExperimentState, Field(description="Current state of this experiment.")]
    stopped_assignments_at: Annotated[
        dt.datetime | None,
        Field(
            description=(
                "The date and time when assignments were stopped. Null if the experiment is "
                "still accepting assignments. This date can change if the experiment's "
                "end date is modified."
            )
        ),
    ]
    stopped_assignments_reason: StopAssignmentReason | None
    design_spec: DesignSpec
    power_analyses: PowerResponse | None
    assign_summary: AssignSummary | None
    webhooks: Annotated[
        list[str],
        Field(
            description=(
                "List of webhook IDs associated with this experiment. "
                "These webhooks are triggered when the experiment is committed."
            ),
        ),
    ] = []

    decision: Annotated[
        str,
        Field(
            description="Record any decision(s) made because of this experiment. Will you launch it, and if so when? "
            "Regardless of positive or negative results, how do any learnings inform next steps or future "
            "hypotheses?"
        ),
    ] = ""
    impact: Annotated[
        Impact,
        Field(
            description="Given the results across your tracked metrics and any other observed effects seen elsewhere, "
            "record an overall summary here. Do they agree or reject your hypotheses? Beyond the metrics tracked, "
            "did variations affect scalability, cost, feedback, or other aspects?"
        ),
    ] = ""


class GetExperimentResponse(ExperimentConfig):
    """An experiment configuration capturing all info at design time when assignment was made."""


class ListExperimentsResponse(ApiBaseModel):
    items: list[ExperimentConfig]


class GetParticipantAssignmentResponse(ApiBaseModel):
    """Describes assignment for a single <experiment, participant> pair."""

    experiment_id: str
    participant_id: str
    assignment: Annotated[
        Assignment | None,
        Field(description="Null if no assignment. Strata are not included."),
    ]


class CreateExperimentResponse(ExperimentConfig):
    """Same as the request but with ids filled for the experiment and arms, and summary info on the assignment."""


class GetExperimentAssignmentsResponse(ApiBaseModel):
    """Describes assignments for all participants and balance test results if available."""

    balance_check: Annotated[
        BalanceCheck | None,
        Field(description="Balance test results if available. Online experiments do not have balance checks."),
    ] = None

    experiment_id: str
    sample_size: int
    assignments: list[Assignment]


class UpdateBanditArmOutcomeRequest(ApiBaseModel):
    """Describes the outcome of a bandit experiment."""

    outcome: float


class SampleCall(ApiBaseModel):
    """A single structured example of an API call an integrator would make.

    The backend fills in everything it knows for a given experiment (e.g. the experiment id in the
    path, a type-correct example outcome in the body); the remaining placeholders (participant id,
    API key) are for the integrator to supply. The FE renders these (including any curl variant)."""

    label: Annotated[str, Field(description='Human-readable label, e.g. "Get assignment".')]
    method: Annotated[str, Field(description='HTTP method, e.g. "GET" or "POST".')]
    path: Annotated[
        str,
        Field(description="Path with the experiment id filled in; remaining {placeholders} are caller-supplied."),
    ]
    headers: Annotated[
        dict[str, str],
        Field(description="Request headers; secrets are placeholders, never real values."),
    ]
    body: Annotated[dict | None, Field(description="Example request body, if any.")] = None
    example_response: Annotated[dict | None, Field(description="Illustrative success response, if any.")] = None


class SampleCalls(ApiBaseModel):
    """The set of example API calls for an experiment, for display in the admin UI."""

    calls: Annotated[list[SampleCall], Field(description="Ordered example calls an integrator would make.")]

    @model_validator(mode="after")
    def labels_are_unique(self) -> Self:
        """Enforce unique labels; the FE keys the rendered list on them."""
        labels = [call.label for call in self.calls]
        duplicates = {label for label in labels if labels.count(label) > 1}
        if duplicates:
            raise ValueError(f"calls must have unique labels; duplicated: {sorted(duplicates)}")
        return self


class TurnConfigResponse(ApiBaseModel):
    """Describes the configuration for Turn.io Evidential App."""

    experiment_id: str
    experiment_name: str
    arm_journey_map: dict[str, str]


# Google has issued service account keys naming either of these token endpoints.
GCP_SERVICE_ACCOUNT_TOKEN_URI = "https://oauth2.googleapis.com/token"  # noqa: S105
GCP_SERVICE_ACCOUNT_LEGACY_TOKEN_URI = "https://accounts.google.com/o/oauth2/token"  # noqa: S105
GCP_SERVICE_ACCOUNT_TOKEN_URIS = (GCP_SERVICE_ACCOUNT_TOKEN_URI, GCP_SERVICE_ACCOUNT_LEGACY_TOKEN_URI)
GCP_SERVICE_ACCOUNT_UNIVERSE_DOMAIN = "googleapis.com"
# Each of these fields must name a URL that starts with the given prefix.
GCP_SERVICE_ACCOUNT_URL_PREFIXES = {
    "auth_uri": "https://accounts.google.com/",
    "auth_provider_x509_cert_url": "https://www.googleapis.com/",
    "client_x509_cert_url": "https://www.googleapis.com/",
}


def validate_gcp_service_account_info_json(serviceaccount_json):
    """Raises a ValueError if decoded does not resemble a JSON string containing GCP Service Account info."""
    try:
        creds = json.loads(serviceaccount_json)
    except json.JSONDecodeError as e:
        raise ValueError("Invalid JSON in service account credentials") from e
    if not isinstance(creds, dict):
        raise ValueError("Service account JSON must be an object")  # noqa: TRY004
    required_fields = {
        "type",
        "project_id",
        "private_key_id",
        "private_key",
        "client_email",
    }
    if not all(field in creds for field in required_fields):
        raise ValueError("Missing required fields in service account JSON")
    if creds["type"] != "service_account":
        raise ValueError('Service account JSON must have type="service_account"')
    return serviceaccount_json


def validate_gcp_service_account_endpoints(serviceaccount_json):
    """Raises a ValueError unless the GCP Service Account info only refers to Google's own endpoints.

    The Google client libraries send requests to token_uri and to hosts derived from universe_domain, so other
    values would let the uploader direct this server's requests to a host of their choosing. The other URL fields
    must also point at Google. universe_domain is optional because not all keys have one.
    """
    try:
        creds = json.loads(serviceaccount_json)
    except json.JSONDecodeError as e:
        raise ValueError("Invalid JSON in service account credentials") from e
    if not isinstance(creds, dict):
        raise ValueError("Service account JSON must be an object")  # noqa: TRY004
    token_uri = creds.get("token_uri")
    if not isinstance(token_uri, str) or token_uri not in GCP_SERVICE_ACCOUNT_TOKEN_URIS:
        raise ValueError(f'Service account JSON must have token_uri="{GCP_SERVICE_ACCOUNT_TOKEN_URI}"')
    for field, prefix in GCP_SERVICE_ACCOUNT_URL_PREFIXES.items():
        value = creds.get(field)
        if not isinstance(value, str) or not value.startswith(prefix):
            raise ValueError(f'Service account JSON must have {field} starting with "{prefix}"')
    if "universe_domain" in creds and creds["universe_domain"] != GCP_SERVICE_ACCOUNT_UNIVERSE_DOMAIN:
        raise ValueError(f'Service account JSON must have universe_domain="{GCP_SERVICE_ACCOUNT_UNIVERSE_DOMAIN}"')
    return serviceaccount_json


type GcpServiceAccountBlob = Annotated[
    str,
    MinLen(4),
    MaxLen(MAX_GCP_SERVICE_ACCOUNT_LEN),
    AfterValidator(validate_gcp_service_account_info_json),
    AfterValidator(validate_gcp_service_account_endpoints),
    Field(
        description="The service account info in the canonical JSON form. Required fields: type, project_id, "
        "private_key_id, private_key, client_email."
    ),
]
