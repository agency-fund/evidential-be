"""Helpers for generating fake frequentist snapshot data."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import cycle

import numpy as np
from scipy import stats
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from xngin.apiserver.routers.common_api_types import (
    ArmAnalysis,
    DesignSpecMetricRequest,
    FreqExperimentAnalysisResponse,
    MetricAnalysis,
)
from xngin.apiserver.routers.common_enums import ExperimentsType
from xngin.apiserver.sqla import tables
from xngin.apiserver.storage.storage_format_converters import ExperimentStorageConverter

VALID_SNAPSHOT_FIELDS = ["num_missing_values", "estimate", "std_error", "p_value", "t_stat"]


@dataclass(frozen=True)
class HistoricalSnapshotProfile:
    """Configures a deterministic fake historical trend for a developer experiment."""

    seed: int
    snapshot_count: int
    start_days_ago: int
    participant_start: int
    participant_step: int
    treatment_effect_start: float
    treatment_effect_end: float
    baseline_scale: float = 0.12
    std_error_start: float = 0.72
    std_error_end: float = 0.31


# uv run xngin-cli snapshots create-fake --dsn="$DATABASE_URL" --exp-id="$EXPERIMENT_ID" --n=10 --random-seed=101
STEADY_GAIN = HistoricalSnapshotProfile(
    seed=101,
    snapshot_count=10,
    start_days_ago=9,
    participant_start=440,
    participant_step=65,
    treatment_effect_start=0.04,
    treatment_effect_end=0.32,
)

# uv run xngin-cli snapshots create-fake --dsn="$DATABASE_URL" --exp-id="$EXPERIMENT_ID" --n=10 --random-seed=202
LATE_BREAKOUT = HistoricalSnapshotProfile(
    seed=202,
    snapshot_count=10,
    start_days_ago=9,
    participant_start=360,
    participant_step=95,
    treatment_effect_start=-0.04,
    treatment_effect_end=0.62,
    baseline_scale=0.1,
    std_error_start=0.95,
    std_error_end=0.22,
)


@dataclass(frozen=True, slots=True)
class ScriptedMetricTrend:
    """Per-arm target means for one metric.

    arm_means follows the experiment's design-spec order, with the first arm as baseline.
    When arm_sd is None, the metric is treated as binary with Bernoulli variance p * (1 - p).
    mean_noise_sd is the final-snapshot wobble in each arm's mean; earlier snapshots scale it
    with sqrt(participant_end / n). Continuous metrics also multiply each arm's SE by
    1 + N(0, profile.se_noise_sd).
    """

    metric_name: str
    arm_means: tuple[float, ...]
    arm_sd: float | None = None
    mean_noise_sd: float = 0.0


@dataclass(frozen=True, slots=True)
class ScriptedSnapshotProfile:
    """A deterministic snapshot series whose effects stay fixed while standard errors shrink as n grows.

    With arrival_noise_sd, daily arrivals wobble around an even split from participant_start to
    participant_end, landing on participant_end on the final day.
    """

    snapshot_count: int
    start_days_ago: int
    participant_start: int
    participant_end: int
    metrics: tuple[ScriptedMetricTrend, ...]
    seed: int = 0
    arrival_noise_sd: float = 0.0
    se_noise_sd: float = 0.0


ENGAGEMENT_INCOME_TRADEOFF = ScriptedSnapshotProfile(
    # Day 1 has nobody. Later days add about 100 participants and day 7 has 600, 200 per arm.
    snapshot_count=7,
    start_days_ago=6,
    participant_start=0,
    participant_end=600,
    seed=404,
    arrival_noise_sd=12.0,
    se_noise_sd=0.08,
    metrics=(
        ScriptedMetricTrend(
            metric_name="is_engaged",
            # Control=0.40; One weird trick=0.56 (significantly higher); Clear need described=0.35 (ns).
            arm_means=(0.40, 0.56, 0.35),
            mean_noise_sd=0.012,
        ),
        ScriptedMetricTrend(
            metric_name="current_income",
            # Control=120; One weird trick=105 (significantly lower); Clear need described=130 (significantly higher).
            arm_means=(120.0, 105.0, 130.0),
            arm_sd=40.0,
            mean_noise_sd=2.0,
        ),
    ),
)


def _get_estimate(arm_analysis: ArmAnalysis) -> float:
    # The API only omits the estimate for arms without values or an empty baseline, which fake snapshots don't create.
    if arm_analysis.estimate is None:
        raise ValueError(f"Fake snapshot arm {arm_analysis.arm_id} has no estimate")
    return arm_analysis.estimate


def recalculate_t_and_p(arm_analysis: ArmAnalysis, df: int = 100) -> None:
    """Recalculate t-stat and p-value after estimate/std-error changes."""
    estimate = _get_estimate(arm_analysis)
    if arm_analysis.std_error is not None and arm_analysis.std_error != 0:
        arm_analysis.t_stat = estimate / arm_analysis.std_error
        arm_analysis.p_value = float(2 * (1 - stats.t.cdf(abs(arm_analysis.t_stat), df=df)))
    elif estimate > 0:
        arm_analysis.t_stat = float("inf")
        arm_analysis.p_value = 0.0
    elif estimate < 0:
        arm_analysis.t_stat = float("-inf")
        arm_analysis.p_value = 0.0
    else:
        arm_analysis.t_stat = None
        arm_analysis.p_value = None


def set_arm_means_and_cis(arm_analyses: list[ArmAnalysis], df: int = 100) -> None:
    """Set each arm's mean and its 95% confidence interval the way the analysis does: the baseline's estimate is
    its mean, and the other arms' estimates are differences from it."""
    baseline_mean = _get_estimate(next(a for a in arm_analyses if a.is_baseline))
    critical_value = float(stats.t.ppf(0.975, df=df))
    for arm_analysis in arm_analyses:
        mean = baseline_mean if arm_analysis.is_baseline else baseline_mean + _get_estimate(arm_analysis)
        arm_analysis.mean = mean
        # The baseline's standard error is its mean's. A difference's standard error combines both arms' mean
        # errors, so assume the arms' errors are equal.
        std_error = arm_analysis.std_error
        if std_error is not None and not arm_analysis.is_baseline:
            std_error /= math.sqrt(2)
        if std_error is None:
            arm_analysis.mean_ci_lower = arm_analysis.mean_ci_upper = None
        else:
            arm_analysis.mean_ci_lower = mean - critical_value * std_error
            arm_analysis.mean_ci_upper = mean + critical_value * std_error


def clear_unavailable_arms(arm_analyses: list[ArmAnalysis]) -> None:
    """Match the analysis API's placeholder for arms marked unavailable with num_missing_values=-1: they have no
    results, and when the baseline is unavailable, the other arms only keep their means."""
    comparison_fields = ("estimate", "p_value", "t_stat", "std_error", "ci_lower", "ci_upper")
    mean_fields = ("mean", "mean_ci_lower", "mean_ci_upper")
    is_baseline_unavailable = any(a.is_baseline and a.num_missing_values < 0 for a in arm_analyses)
    for arm_analysis in arm_analyses:
        cleared_fields: tuple[str, ...]
        if arm_analysis.num_missing_values < 0:
            cleared_fields = comparison_fields + mean_fields
        elif is_baseline_unavailable:
            cleared_fields = comparison_fields
        else:
            continue
        for field in cleared_fields:
            setattr(arm_analysis, field, None)


def validate_freq_experiment(experiment: tables.Experiment) -> None:
    """Raise if the experiment cannot hold frequentist snapshot analysis data."""
    if experiment.experiment_type not in {ExperimentsType.FREQ_ONLINE, ExperimentsType.FREQ_PREASSIGNED}:
        raise ValueError(f"Experiment type must be freq_online or freq_preassigned, got {experiment.experiment_type}")

    if not ExperimentStorageConverter(experiment).get_design_spec_metrics():
        raise ValueError("Experiment has no metrics defined")
    if not experiment.arms:
        raise ValueError("Experiment has no arms defined")


def get_metric_names(experiment: tables.Experiment) -> list[str]:
    """Return metric names defined on a frequentist experiment."""
    return [m.field_name for m in ExperimentStorageConverter(experiment).get_design_spec_metrics()]


def get_arm_ids(experiment: tables.Experiment) -> list[str]:
    """Return all arm ids defined on an experiment."""
    return [arm.id for arm in experiment.arms]


def _get_progress(index: int, count: int) -> float:
    if count <= 1:
        return 1.0
    return index / (count - 1)


def _interpolate(start: float, end: float, progress: float) -> float:
    return start + ((end - start) * progress)


def _get_baseline_arm_id(experiment: tables.Experiment) -> str:
    baseline_arm = next(arm for arm in experiment.arms if arm.position == 1)
    return baseline_arm.id


def _make_arm_analysis(
    arm: tables.Arm,
    *,
    is_baseline: bool,
    estimate: float,
    std_error: float,
    num_missing_values: int,
    df: int = 100,
) -> ArmAnalysis:
    arm_analysis = ArmAnalysis(
        arm_id=arm.id,
        arm_name=arm.name,
        arm_description=arm.description,
        is_baseline=is_baseline,
        num_missing_values=num_missing_values,
        estimate=estimate,
        std_error=std_error,
        t_stat=None,
        p_value=None,
    )
    recalculate_t_and_p(arm_analysis, df=df)
    return arm_analysis


def create_freq_experiment_analysis(
    experiment: tables.Experiment,
    created_at: datetime,
    *,
    metric_name: str | None = None,
    arm_id: str | None = None,
    field: str | None = None,
    value: float | None = None,
    num_participants: int | None = None,
    num_missing_participants: int | None = None,
    treatment_effect: float | None = None,
    baseline_scale: float = 0.15,
    std_error: float | None = None,
    rng: np.random.Generator | None = None,
) -> FreqExperimentAnalysisResponse:
    """Create one fake frequentist analysis payload."""
    rng = rng or np.random.default_rng()
    validate_freq_experiment(experiment)

    metric_analyses = []
    baseline_arm_id = _get_baseline_arm_id(experiment)

    for metric_index, metric_obj in enumerate(ExperimentStorageConverter(experiment).get_design_spec_metrics()):
        metric_field_name = metric_obj.field_name
        arm_analyses = []

        for arm_index, arm in enumerate(experiment.arms):
            is_baseline = arm.id == baseline_arm_id
            metric_offset = metric_index * 0.015
            baseline_estimate = float(rng.normal(0, baseline_scale)) + metric_offset
            treatment_estimate = (
                treatment_effect if treatment_effect is not None else float(rng.normal(0.18 + metric_offset, 0.11))
            )
            estimate = baseline_estimate if is_baseline else treatment_estimate + float(rng.normal(0, 0.035))
            derived_std_error = max(
                0.05,
                std_error if std_error is not None else abs(float(rng.normal(0.6, 0.08))),
            )
            missing_values = max(0, int(rng.normal(2 + metric_index + arm_index, 1.2)))

            arm_analysis = _make_arm_analysis(
                arm,
                is_baseline=is_baseline,
                estimate=estimate,
                std_error=derived_std_error,
                num_missing_values=missing_values,
            )

            targeted = (metric_name is None or metric_name == metric_field_name) and (
                arm_id is None or arm_id == arm.id
            )
            if targeted and field is not None and value is not None:
                # The CLI parses values as floats, but num_missing_values is an int field.
                setattr(arm_analysis, field, int(value) if field == "num_missing_values" else value)
                if field in {"estimate", "std_error"}:
                    recalculate_t_and_p(arm_analysis)

            arm_analyses.append(arm_analysis)

        # After the overrides, so an overridden estimate also moves the means.
        set_arm_means_and_cis(arm_analyses)
        clear_unavailable_arms(arm_analyses)
        metric_analyses.append(
            MetricAnalysis(
                metric_name=metric_field_name,
                metric=DesignSpecMetricRequest.model_validate(metric_obj),
                arm_analyses=arm_analyses,
            )
        )

    return FreqExperimentAnalysisResponse(
        experiment_id=experiment.id,
        metric_analyses=metric_analyses,
        num_participants=num_participants if num_participants is not None else int(rng.integers(500, 2001)),
        num_missing_participants=(
            num_missing_participants if num_missing_participants is not None else int(rng.integers(0, 51))
        ),
        created_at=created_at,
    )


def build_historical_snapshot_payloads(
    experiment: tables.Experiment,
    profile: HistoricalSnapshotProfile,
    *,
    end_at: datetime | None = None,
) -> list[FreqExperimentAnalysisResponse]:
    """Build a deterministic series of historical snapshots for a dev experiment."""
    validate_freq_experiment(experiment)

    rng = np.random.default_rng(profile.seed)
    end_at = end_at or datetime.now(UTC)
    start_at = end_at - timedelta(days=profile.start_days_ago)
    payloads: list[FreqExperimentAnalysisResponse] = []

    for snapshot_index in range(profile.snapshot_count):
        progress = _get_progress(snapshot_index, profile.snapshot_count)
        created_at = start_at + timedelta(days=snapshot_index)
        num_participants = profile.participant_start + round(profile.participant_step * snapshot_index)
        missing_participants = max(0, round((profile.snapshot_count - snapshot_index - 1) * 0.9) + (snapshot_index % 2))
        treatment_effect = _interpolate(
            profile.treatment_effect_start,
            profile.treatment_effect_end,
            progress,
        ) + float(rng.normal(0, 0.018))
        std_error = max(
            0.05,
            _interpolate(profile.std_error_start, profile.std_error_end, progress) + float(rng.normal(0, 0.02)),
        )

        payloads.append(
            create_freq_experiment_analysis(
                experiment,
                created_at,
                num_participants=num_participants,
                num_missing_participants=min(missing_participants, num_participants // 8),
                treatment_effect=treatment_effect,
                baseline_scale=profile.baseline_scale,
                std_error=std_error,
                rng=rng,
            )
        )

    return payloads


def _arms_in_design_order(experiment: tables.Experiment) -> list[tables.Arm]:
    """Arms in design-spec order. Scripted means line up with this list, and the first arm is the baseline."""

    def position(arm: tables.Arm) -> int:
        assert arm.position is not None, f"Arm {arm.id} has no design-spec position"
        return arm.position

    arms = sorted(experiment.arms, key=position)
    if not arms or arms[0].position != 1:
        raise ValueError("Scripted snapshots apply effects in design-spec order, starting with the baseline arm")
    return arms


def _participant_totals(profile: ScriptedSnapshotProfile, rng: np.random.Generator) -> list[int]:
    """One total per snapshot. Noisy arrivals still start at participant_start and end at participant_end."""
    count = profile.snapshot_count
    if count == 1 or profile.arrival_noise_sd == 0:
        return [
            round(_interpolate(profile.participant_start, profile.participant_end, _get_progress(index, count)))
            for index in range(count)
        ]
    steps = count - 1
    gain = profile.participant_end - profile.participant_start
    deviations = rng.normal(0, profile.arrival_noise_sd, size=steps)
    deviations -= deviations.mean()
    increments = np.rint(gain / steps + deviations).astype(int)
    increments[-1] += gain - int(increments.sum())
    if np.any(increments <= 0):
        raise ValueError(f"Arrival noise produced a day with no new participants: {increments.tolist()}")
    return [profile.participant_start, *(profile.participant_start + np.cumsum(increments)).tolist()]


def _unavailable_arm_analysis(arm: tables.Arm, *, is_baseline: bool) -> ArmAnalysis:
    """An arm with no participants yet. -1 marks the analysis unavailable, matching the analysis API."""
    return ArmAnalysis(
        arm_id=arm.id,
        arm_name=arm.name,
        arm_description=arm.description,
        is_baseline=is_baseline,
        num_missing_values=-1,
        estimate=None,
        std_error=None,
        t_stat=None,
        p_value=None,
    )


def _metric_analysis_for_snapshot(
    arms: Sequence[tables.Arm],
    metric_obj: DesignSpecMetricRequest,
    trend: ScriptedMetricTrend,
    *,
    n_arm: float,
    scale: float,
    df: int,
    critical: float,
    se_noise_sd: float,
    rng: np.random.Generator,
) -> MetricAnalysis:
    """Build one metric's arm analyses for a scripted snapshot. arms[0] is the baseline.

    n_arm: per-arm sample size for this snapshot (sets arm mean and difference SEs).
    scale: sqrt(participant_end / n), scaling mean_noise_sd so earlier snapshots wobble more.
    df: residual degrees of freedom (num_participants - n_arms).
    critical: two-sided 95% t critical value at df.
    se_noise_sd: multiplicative wobble applied to continuous-metric SEs.
    """
    is_continuous = trend.arm_sd is not None
    variances = [trend.arm_sd**2 if trend.arm_sd is not None else mean * (1.0 - mean) for mean in trend.arm_means]
    noisy_means: list[float] = []
    for mean in trend.arm_means:
        if trend.mean_noise_sd > 0:
            # Early snapshots are noisier by about the same factor as their standard errors.
            mean += float(rng.normal(0, trend.mean_noise_sd * scale))
        if not is_continuous:
            mean = min(1.0, max(0.0, mean))
        noisy_means.append(mean)

    baseline_mean = noisy_means[0]
    baseline_var = variances[0]
    arm_analyses: list[ArmAnalysis] = []
    for index, (arm, mean, variance) in enumerate(zip(arms, noisy_means, variances, strict=True)):
        is_baseline = index == 0
        se_factor = max(0.25, 1 + float(rng.normal(0, se_noise_sd))) if (is_continuous and se_noise_sd > 0) else 1.0
        estimate = mean if is_baseline else mean - baseline_mean
        mean_se = math.sqrt(variance / n_arm) * se_factor
        std_error = mean_se if is_baseline else math.sqrt((baseline_var + variance) / n_arm) * se_factor
        arm_analysis = _make_arm_analysis(
            arm,
            is_baseline=is_baseline,
            estimate=estimate,
            std_error=std_error,
            num_missing_values=0,
            df=df,
        )
        arm_analysis.ci_lower = estimate - critical * std_error
        arm_analysis.ci_upper = estimate + critical * std_error
        arm_analysis.mean = mean
        arm_analysis.mean_ci_lower = mean - critical * mean_se
        arm_analysis.mean_ci_upper = mean + critical * mean_se
        arm_analyses.append(arm_analysis)

    return MetricAnalysis(
        metric_name=metric_obj.field_name,
        metric=metric_obj,
        arm_analyses=arm_analyses,
    )


def build_scripted_snapshot_payloads(
    experiment: tables.Experiment,
    profile: ScriptedSnapshotProfile,
    *,
    end_at: datetime | None = None,
) -> list[FreqExperimentAnalysisResponse]:
    """Build snapshots whose treatment effects stay fixed and whose standard errors shrink as n grows.

    A snapshot with no participants yet has no estimates.
    """
    validate_freq_experiment(experiment)
    arms = _arms_in_design_order(experiment)
    metric_objs = ExperimentStorageConverter(experiment).get_design_spec_metrics()
    trends = {metric.metric_name: metric for metric in profile.metrics}
    metric_names = {metric.field_name for metric in metric_objs}
    if set(trends) != metric_names:
        raise ValueError(
            f"Scripted snapshot metrics {sorted(trends)} do not match the experiment's {sorted(metric_names)}"
        )
    n_arms = len(arms)
    for metric_name, trend in trends.items():
        if len(trend.arm_means) != n_arms:
            raise ValueError(
                f"Scripted snapshot for {metric_name} has {len(trend.arm_means)} arms and the experiment has {n_arms}"
            )

    rng = np.random.default_rng(profile.seed)
    totals = _participant_totals(profile, rng)
    end_at = end_at or datetime.now(UTC)
    start_at = end_at - timedelta(days=profile.start_days_ago)
    payloads: list[FreqExperimentAnalysisResponse] = []

    for snapshot_index, num_participants in enumerate(totals):
        if num_participants < 0:
            raise ValueError(f"Scripted snapshot has a negative sample size: {num_participants}")
        if num_participants == 0:
            metric_analyses = [
                MetricAnalysis(
                    metric_name=metric_obj.field_name,
                    metric=metric_obj,
                    arm_analyses=[_unavailable_arm_analysis(arm, is_baseline=i == 0) for i, arm in enumerate(arms)],
                )
                for metric_obj in metric_objs
            ]
        else:
            if num_participants <= n_arms:
                raise ValueError(
                    f"Scripted snapshot needs more participants than arms, got {num_participants} participants "
                    f"and {n_arms} arms"
                )
            # Residual degrees of freedom for an arm-indicator regression, matching the frequentist analysis.
            df = num_participants - n_arms
            critical = float(stats.t.ppf(0.975, df=df))
            scale = math.sqrt(profile.participant_end / num_participants)
            n_arm = num_participants / n_arms
            metric_analyses = [
                _metric_analysis_for_snapshot(
                    arms,
                    metric_obj,
                    trends[metric_obj.field_name],
                    n_arm=n_arm,
                    scale=scale,
                    df=df,
                    critical=critical,
                    se_noise_sd=profile.se_noise_sd,
                    rng=rng,
                )
                for metric_obj in metric_objs
            ]
        payloads.append(
            FreqExperimentAnalysisResponse(
                experiment_id=experiment.id,
                metric_analyses=metric_analyses,
                num_participants=num_participants,
                num_missing_participants=0,
                created_at=start_at + timedelta(days=snapshot_index),
            )
        )

    return payloads


def seed_snapshots(
    session: Session,
    experiment: tables.Experiment,
    profile: HistoricalSnapshotProfile | ScriptedSnapshotProfile,
) -> int:
    """Insert fake analysis snapshots for one experiment if none exist yet."""
    existing_snapshot_id = session.scalar(
        select(tables.Snapshot.id).where(tables.Snapshot.experiment_id == experiment.id).limit(1)
    )
    if existing_snapshot_id is not None:
        return 0

    # Refresh relationships here because bootstrap has only loaded the Experiment row, not its arms.
    session.refresh(experiment, ["arms"])
    match profile:
        case HistoricalSnapshotProfile():
            payloads = build_historical_snapshot_payloads(experiment, profile)
        case ScriptedSnapshotProfile():
            payloads = build_scripted_snapshot_payloads(experiment, profile)

    snapshots = [
        tables.Snapshot(
            experiment_id=experiment.id,
            created_at=payload.created_at,
            updated_at=payload.created_at,
            status="success",
            data=payload.model_dump(mode="json"),
        )
        for payload in payloads
    ]
    session.add_all(snapshots)
    return len(snapshots)


def get_freq_experiment_for_cli(session: Session, exp_id: str) -> tables.Experiment:
    """Load an experiment and its arms for CLI snapshot operations."""
    stmt = select(tables.Experiment).where(tables.Experiment.id == exp_id).options(joinedload(tables.Experiment.arms))
    experiment = session.scalars(stmt).unique().one_or_none()
    if experiment is None:
        raise ValueError(f"Experiment {exp_id} not found")
    validate_freq_experiment(experiment)
    return experiment


def create_fake_snapshots(
    session: Session,
    experiment: tables.Experiment,
    *,
    start_date: datetime | None = None,
    n: int = 1,
    arm_id: str | None = None,
    metric_name: str | None = None,
    field: str | None = None,
    values: list[float] | None = None,
    random_seed: int | None = None,
) -> list[tables.Snapshot]:
    """Insert fake snapshots for manual CLI use."""
    base_date = start_date or datetime.now(UTC)
    value_cycle = cycle(values) if values else None
    rng = np.random.default_rng(random_seed)
    snapshots = []

    for index in range(n):
        snapshot_date = base_date + timedelta(days=index)
        value = next(value_cycle) if value_cycle else None
        snapshot_data = create_freq_experiment_analysis(
            experiment=experiment,
            created_at=snapshot_date,
            metric_name=metric_name,
            arm_id=arm_id,
            field=field,
            value=value,
            rng=rng,
        )
        snapshot = tables.Snapshot(
            experiment_id=experiment.id,
            created_at=snapshot_date,
            updated_at=snapshot_date,
            status="success",
            data=snapshot_data.model_dump(mode="json"),
        )
        session.add(snapshot)
        snapshots.append(snapshot)

    return snapshots
