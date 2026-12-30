"""Tests for cluster randomization power analysis, including using wide_dwh test data."""

import math
from compression import zstd
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from xngin.apiserver.routers.common_api_types import DesignSpecMetric
from xngin.apiserver.routers.common_enums import MetricPowerAnalysisMessageType, MetricType
from xngin.stats.cluster_power import (
    calculate_design_effect,
    calculate_effective_sample_size,
    calculate_num_clusters_needed,
    solve_for_mde_cluster,
    solve_for_mde_cluster_impl,
    solve_for_sample_size_cluster,
)
from xngin.stats.individual_power import solve_for_mde_individual_impl


@pytest.fixture(scope="module")
def wide_dwh_data():
    """Load the wide_dwh test dataset."""
    data_path = Path(__file__).parent.parent / "apiserver" / "testdata" / "wide_dwh.csv.zst"
    with zstd.open(data_path, "rb") as f:
        return pd.read_csv(f)


class TestDataExploration:
    """Explore and verify the wide_dwh test data structure."""

    def test_cluster_structure(self, wide_dwh_data):
        """Verify cluster structure."""
        assert len(wide_dwh_data) == 1000
        assert "cluster_id" in wide_dwh_data.columns

        n_clusters = wide_dwh_data["cluster_id"].nunique()
        cluster_sizes = wide_dwh_data.groupby("cluster_id").size()

        assert n_clusters == 20
        assert cluster_sizes.min() > 0  # No empty clusters


class TestCalculateDesignEffect:
    def test_calculate_design_effect(self):
        """Test design effect calculation."""
        # ICC=0 → DEFF=1 (no clustering effect)
        assert calculate_design_effect(icc=0.0, avg_cluster_size=50) == 1.0

        # ICC=0.05, m=50 → DEFF = 1 + (50-1)*0.05 = 3.45
        deff = calculate_design_effect(icc=0.05, avg_cluster_size=50)
        assert deff == pytest.approx(3.45)

    def test_deff_world_bank_example(self):
        """
        Verify DEFF formula against World Bank blog example.

        Example values:
        - ICC = 0.39
        - Average cluster size = 6.0
        - CV = 5.16

        World Bank reports:
        - Standard design effect (DEFT) = 1.72 → DEFF = 2.95
        - With CV adjustment (DEFT) = 8.08 → DEFF = 65.25
        """
        icc = 0.39
        avg_cluster_size = 6.0
        cv = 5.16

        # Test standard DEFF (without CV)
        deff_standard = calculate_design_effect(icc, avg_cluster_size, cv=0.0)
        expected_deff_standard = 1 + (avg_cluster_size - 1) * icc  # 2.95
        assert deff_standard == pytest.approx(expected_deff_standard, rel=0.01)

        # World Bank reports DEFT = 1.72, which means DEFF = 1.72² = 2.9584
        deft_standard = math.sqrt(deff_standard)
        assert deft_standard == pytest.approx(1.72, rel=0.01)

        # Test DEFF with CV adjustment
        # World Bank reports DEFT = 8.08, which means DEFF = 8.08² = 65.2864
        deff_with_cv = calculate_design_effect(icc, avg_cluster_size, cv)
        assert deff_with_cv == pytest.approx(65.2864, rel=0.01)

        # Verify DEFT matches what World Bank reports
        deft_with_cv = math.sqrt(deff_with_cv)
        assert deft_with_cv == pytest.approx(8.08, rel=0.01)

    def test_world_bank_mde_calculation(self):
        """
        Replicate World Bank MDE calculation to verify DEFF formula.

        Their parameters:
        - N = 31,068 workers
        - 5,172 firms (clusters)
        - Average cluster size = 6.0
        - ICC = 0.39
        - CV = 5.16

        They report:
        - Standard MDE = 0.055 s.d. (with basic DEFF)
        - MDE with CV = 0.26 s.d. (from simulations)
        - Ratio = 4.73
        """
        # World Bank parameters
        icc = 0.39
        avg_cluster_size = 6.0
        cv = 5.16

        # Calculate DEFFs
        deff_standard = calculate_design_effect(icc, avg_cluster_size, cv=0.0)
        deff_with_cv = calculate_design_effect(icc, avg_cluster_size, cv)

        # Calculate DEFTs
        deft_standard = math.sqrt(deff_standard)
        deft_with_cv = math.sqrt(deff_with_cv)

        # MDE scales with DEFT (square root of DEFF)
        # So the ratio of MDEs should equal the ratio of DEFTs
        mde_ratio = 0.26 / 0.055  # From World Bank
        deft_ratio = deft_with_cv / deft_standard

        # The ratios should match
        assert deft_ratio == pytest.approx(mde_ratio, rel=0.01)

    @pytest.mark.parametrize(
        ("icc", "avg_cluster_size", "cv", "expected"),
        [
            pytest.param(0.0, 30, 0.0, 1.0, id="no_clustering"),
            pytest.param(1.0, 30, 0.0, 30.0, id="perfect_clustering"),
            # DEFF = 1 + (30-1)*0.15 = 5.35
            pytest.param(0.15, 30, 0.0, pytest.approx(5.35), id="fake_school_no_cv"),
            # DEFF = 1 + 0.15 * [(30-1) + 30*(1.5²)] = 15.475
            pytest.param(0.15, 30, 1.5, pytest.approx(15.475), id="fake_school_cv_1.5"),
        ],
    )
    def test_calculate_design_effect_parametrized(self, icc, avg_cluster_size, cv, expected):
        if cv == 0.0:
            deff = calculate_design_effect(icc=icc, avg_cluster_size=avg_cluster_size)
        else:
            deff = calculate_design_effect(icc=icc, avg_cluster_size=avg_cluster_size, cv=cv)
        assert deff == expected

    @pytest.mark.parametrize(
        ("icc", "avg_cluster_size", "cv", "expected_error"),
        [
            pytest.param(1.5, 30, 0.0, "ICC must be between 0 and 1, got 1.5", id="invalid_icc"),
            pytest.param(0.15, 0, 0.0, "Cluster size must be >= 1, got 0", id="invalid_cluster_size"),
            pytest.param(0.15, 30, -1.0, "CV must be >= 0, got -1.0", id="invalid_cv"),
        ],
    )
    def test_calculate_design_effect_invalid_params(self, icc, avg_cluster_size, cv, expected_error):
        with pytest.raises(ValueError, match=expected_error):
            calculate_design_effect(icc=icc, avg_cluster_size=avg_cluster_size, cv=cv)


def test_partial_cluster_params_are_rejected():
    with pytest.raises(ValidationError, match="icc, avg_cluster_size, and cv must all be set together"):
        DesignSpecMetric(
            field_name="test_score",
            metric_type=MetricType.NUMERIC,
            metric_baseline=100,
            metric_target=110,
            metric_stddev=20,
            available_n=1000,
            available_nonnull_n=1000,
            icc=0.15,  # avg_cluster_size and cv intentionally omitted
        )

    with pytest.raises(ValidationError, match="icc, avg_cluster_size, and cv must all be set together"):
        DesignSpecMetric(
            field_name="test_score",
            metric_type=MetricType.NUMERIC,
            metric_baseline=100,
            metric_target=110,
            metric_stddev=20,
            available_n=1000,
            available_nonnull_n=1000,
            icc=0.15,
            avg_cluster_size=30,
        )


def test_calculate_effective_sample_size():
    """Test effective sample size calculation."""
    # 1000 participants / DEFF of 2 = 500 effective
    effective_n = calculate_effective_sample_size(total_n=1000, deff=2.0)
    assert effective_n == 500

    effective_n = calculate_effective_sample_size(total_n=720, deff=5.35)
    assert effective_n == 134

    effective_n = calculate_effective_sample_size(total_n=1000, deff=1.0)
    assert effective_n == 1000


def test_calculate_num_clusters_needed_typical_school():
    n_clusters = calculate_num_clusters_needed(n_individual=63, avg_cluster_size=30, deff=5.35)
    assert n_clusters == 12


def test_calculate_num_clusters_needed_rounds_up():
    n = calculate_num_clusters_needed(n_individual=60, avg_cluster_size=30, deff=5.0)
    assert n == 10

    n = calculate_num_clusters_needed(n_individual=60.03, avg_cluster_size=30, deff=5.0)
    assert n == 11


def test_calculate_num_clusters_needed_no_clustering():
    n = calculate_num_clusters_needed(n_individual=100, avg_cluster_size=25, deff=1.0)
    assert n == 4


def test_calculate_num_clusters_needed_high_deff():
    n_low = calculate_num_clusters_needed(n_individual=60, avg_cluster_size=30, deff=2.0)
    n_high = calculate_num_clusters_needed(n_individual=60, avg_cluster_size=30, deff=10.0)
    assert n_low == 4
    assert n_high == 20


def test_solve_for_mde_cluster_impl_no_clustering():
    ind_metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
    )
    clust_metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.0,
        avg_cluster_size=30,
        cv=0.0,
    )

    ind_result = solve_for_mde_individual_impl(desired_n=1000, metric=ind_metric, n_arms=2)
    clust_result = solve_for_mde_cluster_impl(desired_n=1000, metric=clust_metric, n_arms=2)

    assert clust_result.target_possible == pytest.approx(ind_result.target_possible)
    assert clust_result.pct_change_possible == pytest.approx(ind_result.pct_change_possible)


def test_solve_for_mde_cluster_impl_higher_with_clustering():
    ind_metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
    )
    clust_metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    ind_result = solve_for_mde_individual_impl(desired_n=600, metric=ind_metric, n_arms=2)
    clust_result = solve_for_mde_cluster_impl(desired_n=600, metric=clust_metric, n_arms=2)

    assert ind_result.target_possible == pytest.approx(104.6, rel=0.01)
    assert ind_result.pct_change_possible == pytest.approx(0.046, rel=0.01)
    # Achievable MDE is higher with clustering because the effective sample size is smaller:
    # With 600 participants, ICC=0.15, m=30:
    # DEFF = 5.35, effective_n = 600/5.35 = 112
    # MDE should be ~10.68 points (10.68% change)
    assert clust_result.target_possible == pytest.approx(110.7, rel=0.01)
    assert clust_result.pct_change_possible == pytest.approx(0.1068, rel=0.01)


def test_solve_for_mde_cluster_impl_binary_metric():
    metric = DesignSpecMetric(
        field_name="conversion",
        metric_type=MetricType.BINARY,
        metric_baseline=0.10,
        icc=0.05,
        avg_cluster_size=50,
        cv=0.0,
    )

    result = solve_for_mde_cluster_impl(desired_n=1000, metric=metric, n_arms=2)

    # Binary metric with clustering
    # DEFF = 1 + (50-1)*0.05 = 3.45
    # The primary bound is the detectable positive lift; the _lower fields report the
    # detectable decrease (asymmetric because Cohen's h is symmetric, probability space is not).
    assert result.target_possible == pytest.approx(0.2189, rel=0.01)
    assert result.pct_change_possible == pytest.approx(1.1887, rel=0.01)
    assert result.target_possible_lower == pytest.approx(0.0243, rel=0.01)
    assert result.pct_change_possible_lower == pytest.approx(-0.7566, rel=0.01)


def test_solve_for_mde_cluster_impl_unbalanced():
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_mde_cluster_impl(desired_n=1000, metric=metric, n_arms=2, arm_weights=[20, 80])

    assert result.target_possible == pytest.approx(110.35, rel=0.01)
    assert result.pct_change_possible == pytest.approx(0.1035, rel=0.01)


def test_solve_for_mde_cluster_impl_with_cv():
    """Test that CV increases MDE (makes detection harder)."""
    metric_no_cv = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )
    metric_high_cv = metric_no_cv.model_copy(update={"cv": 1.5})

    result_no_cv = solve_for_mde_cluster_impl(desired_n=720, metric=metric_no_cv, n_arms=2)
    result_high_cv = solve_for_mde_cluster_impl(desired_n=720, metric=metric_high_cv, n_arms=2)

    # CV increases DEFF, which increases MDE
    assert result_no_cv.target_possible is not None
    assert result_high_cv.target_possible is not None
    assert result_no_cv.pct_change_possible is not None
    assert result_high_cv.pct_change_possible is not None
    assert result_high_cv.target_possible > result_no_cv.target_possible
    assert result_no_cv.target_possible == pytest.approx(110.3, rel=0.01)
    assert result_high_cv.target_possible == pytest.approx(116.89, rel=0.01)
    assert result_high_cv.pct_change_possible > result_no_cv.pct_change_possible


@pytest.mark.parametrize(
    "desired_n",
    [
        # Each of these produced a *different* opaque error before the guard, all from the same
        # root cause: effective_n = int(desired_n / DEFF) collapsing below a runnable size.
        pytest.param(50_000, id="effective_n_0_was_chosen_sample_size_must_be_positive"),
        pytest.param(150_000, id="effective_n_1_was_zero_division"),
        pytest.param(290_000, id="effective_n_2_was_different_signs"),
        pytest.param(390_000, id="effective_n_3_was_different_signs"),
    ],
)
def test_solve_for_mde_cluster_impl_high_deff_raises_clear_error(desired_n):
    """A very high ICC with large, few clusters inflates DEFF so much that the effective sample
    size collapses below a usable size even for a large desired_n. Instead of the old misleading
    "increase your sample size" errors, we raise a clear message pointing at the clustering structure.

    Mirrors the reported edge case: ethnicity-clustered current_income with 6 natural clusters of
    ~166,667 each and ICC≈0.589, giving DEFF≈98,227.
    """
    metric = DesignSpecMetric(
        field_name="current_income",
        metric_type=MetricType.NUMERIC,
        metric_baseline=50_000,
        metric_stddev=20_000,
        icc=0.5893605541543318,
        avg_cluster_size=166_667,
        cv=0.0,
    )

    with pytest.raises(ValueError, match="Clustering inflates the required sample size") as excinfo:
        solve_for_mde_cluster_impl(desired_n=desired_n, metric=metric, n_arms=2)

    message = str(excinfo.value)
    assert "Chosen sample size must be positive" not in message


def test_solve_for_mde_cluster_impl_high_deff_ok_once_effective_n_usable():
    """Same extreme clustering, but a large enough desired_n yields a usable effective sample size
    (>= 2 per arm), so the calculation proceeds normally rather than erroring."""
    metric = DesignSpecMetric(
        field_name="current_income",
        metric_type=MetricType.NUMERIC,
        metric_baseline=50_000,
        metric_stddev=20_000,
        icc=0.5893605541543318,
        avg_cluster_size=166_667,
        cv=0.0,
    )

    # DEFF ≈ 98,227 → effective_n = int(400_000 / 98_227) = 4 → 2 per balanced arm.
    result = solve_for_mde_cluster_impl(desired_n=400_000, metric=metric, n_arms=2)

    assert result.deff == pytest.approx(98227.37, rel=1e-4)
    assert result.effective_n == 4
    assert result.target_possible == pytest.approx(163069.79, rel=1e-4)
    assert result.pct_change_possible == pytest.approx(2.2614, rel=1e-4)


def test_solve_for_mde_cluster_populates_all_fields():
    """In MDE mode, the wrapper populates per-arm cluster counts, DEFF, and effective_n
    so the FE doesn't fall back to stale values from a prior power check."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    analysis = solve_for_mde_cluster(metric=metric, desired_n=600, n_arms=2)

    # MDE math itself is unchanged from the existing _impl tests.
    assert analysis.target_n == 600
    assert analysis.target_possible == pytest.approx(110.68, rel=0.01)
    assert analysis.pct_change_possible == pytest.approx(0.1068, rel=0.01)
    assert analysis.sufficient_n is None  # not applicable in MDE mode

    # The new fields.
    expected_deff = calculate_design_effect(icc=0.15, avg_cluster_size=30, cv=0.0)
    assert analysis.design_effect == pytest.approx(expected_deff)
    assert analysis.effective_sample_size == calculate_effective_sample_size(600, expected_deff)

    # Equal split across 2 arms: 300 each, rounded up to whole clusters of size 30 → 10 per arm.
    assert analysis.clusters_per_arm == [10, 10]
    assert analysis.n_per_arm == [300, 300]
    assert analysis.num_clusters_total == 20
    assert sum(analysis.clusters_per_arm) == analysis.num_clusters_total

    # The user-facing message should mention the cluster count.
    assert analysis.msg is not None
    assert analysis.msg.type == MetricPowerAnalysisMessageType.SUFFICIENT
    assert "20 clusters" in analysis.msg.msg


def test_solve_for_mde_cluster_respects_arm_weights():
    """Unequal arm weights produce proportional per-arm cluster splits, and all
    response fields are populated consistently (cf. test_solve_for_mde_cluster_populates_all_fields)."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    # 3:1 weighting on 800 participants → 600 in arm 0, 200 in arm 1.
    analysis = solve_for_mde_cluster(metric=metric, desired_n=800, n_arms=2, arm_weights=[3.0, 1.0])

    # Top-level sample-size fields.
    assert analysis.target_n == 800
    assert analysis.sufficient_n is None
    assert analysis.target_possible is not None
    assert analysis.pct_change_possible is not None

    # Cluster shape.
    expected_deff = calculate_design_effect(icc=0.15, avg_cluster_size=30, cv=0.0)
    assert analysis.design_effect == pytest.approx(expected_deff)
    assert analysis.effective_sample_size == calculate_effective_sample_size(800, expected_deff)

    # 600 / 30 = 20 clusters, 200 / 30 = 6.67 → ceil to 7.
    assert analysis.n_per_arm == [600, 200]
    assert analysis.clusters_per_arm == [20, 7]
    assert analysis.num_clusters_total == 27
    assert sum(analysis.clusters_per_arm) == analysis.num_clusters_total

    # Message.
    assert analysis.msg is not None
    assert analysis.msg.type == MetricPowerAnalysisMessageType.SUFFICIENT
    assert "27 clusters" in analysis.msg.msg


def test_solve_for_mde_cluster_unbalanced_has_larger_mde():
    """Unbalanced arm splits should yield a larger MDE than a balanced split of
    the same total n, because the smaller arm becomes the statistical bottleneck.
    Regression test for arm_weights previously being dropped before reaching
    solve_for_mde_individual_impl."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_stddev=20,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    balanced = solve_for_mde_cluster(metric=metric, desired_n=800, n_arms=2)
    unbalanced = solve_for_mde_cluster(metric=metric, desired_n=800, n_arms=2, arm_weights=[3.0, 1.0])

    assert balanced.target_possible is not None
    assert unbalanced.target_possible is not None
    assert balanced.pct_change_possible is not None
    assert unbalanced.pct_change_possible is not None

    assert unbalanced.target_possible > balanced.target_possible
    assert unbalanced.pct_change_possible > balanced.pct_change_possible


def test_solve_for_sample_size_cluster_missing_baseline():
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=None,  # Missing!
        metric_target=110,
        metric_stddev=20,
        available_n=1000,
        available_nonnull_n=1000,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.target_n is None
    assert result.num_clusters_total is None
    assert result.clusters_per_arm is None
    assert result.n_per_arm is None
    assert result.design_effect is None
    assert result.effective_sample_size is None

    assert result.metric_spec.icc == 0.15
    assert result.metric_spec.avg_cluster_size == 30

    assert result.msg is not None


def test_solve_for_sample_size_cluster_balanced():
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=1000,
        available_nonnull_n=1000,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.metric_spec.icc == 0.15
    assert result.metric_spec.avg_cluster_size == 30

    assert result.num_clusters_total == 24
    assert result.clusters_per_arm == [12, 12]
    assert result.n_per_arm == [360, 360]
    assert result.design_effect == pytest.approx(5.35)
    assert result.effective_sample_size == 134
    assert result.sufficient_n is True
    assert result.target_n == 720
    assert result.target_possible is None

    assert result.msg is not None
    assert result.msg.type == MetricPowerAnalysisMessageType.SUFFICIENT
    msg_values = result.msg.values  # noqa: PD011
    assert msg_values is not None
    assert msg_values["target_n"] == result.target_n
    assert msg_values["num_clusters_total"] == result.num_clusters_total
    assert "You need at least 720 units across 24 clusters" in result.msg.msg
    assert "You need at least 128 units" not in result.msg.msg
    assert result.msg.msg == result.msg.source_msg.format_map(msg_values)


def test_solve_for_sample_size_cluster_uses_cluster_target_for_sufficiency():
    """Test that the cluster-level target n is used for sufficiency, not the individual-level target."""
    desired_n = 200
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=200,
        available_nonnull_n=desired_n,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)
    expected_result = solve_for_mde_cluster_impl(
        metric=metric,
        desired_n=desired_n,
        n_arms=2,
    )
    individual_target_possible = solve_for_mde_individual_impl(
        metric=metric,
        desired_n=desired_n,
        n_arms=2,
    ).target_possible

    assert result.target_n == 720
    assert result.sufficient_n is False
    assert result.target_possible == pytest.approx(expected_result.target_possible)
    assert result.pct_change_possible == pytest.approx(expected_result.pct_change_possible)
    assert result.target_possible is not None
    assert individual_target_possible is not None
    assert expected_result.target_possible is not None
    assert expected_result.pct_change_possible is not None
    assert result.target_possible > individual_target_possible

    assert result.msg is not None
    assert result.msg.type == MetricPowerAnalysisMessageType.INSUFFICIENT
    msg_values = result.msg.values  # noqa: PD011
    assert msg_values is not None
    assert msg_values["target_n"] == result.target_n
    assert msg_values["additional_n_needed"] == 520
    assert msg_values["pct_change_possible"] == round(expected_result.pct_change_possible, 4)
    assert "You need at least 720 units across 24 clusters" in result.msg.msg
    assert "You need at least 128 units" not in result.msg.msg
    assert result.msg.msg == result.msg.source_msg.format_map(msg_values)


def test_solve_for_sample_size_cluster_enough_clusters_stays_sufficient():
    """A cluster count at least as large as the design needs does not change a sufficient result."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=1000,
        available_nonnull_n=1000,
        available_n_clusters=24,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.num_clusters_total == 24
    assert result.target_n == 720
    assert result.sufficient_n is True
    assert result.target_possible is None
    assert result.msg is not None
    assert result.msg.type == MetricPowerAnalysisMessageType.SUFFICIENT


@pytest.mark.parametrize(
    ("available_n", "available_n_clusters"),
    [
        # 1000 units cover the 720-unit target; 20 clusters do not cover 24.
        pytest.param(1000, 20, id="units_enough"),
        # 200 units and 5 clusters are both short, and 5 * 30 is the tighter sample.
        pytest.param(200, 5, id="both_short"),
    ],
)
def test_solve_for_sample_size_cluster_insufficient_clusters(available_n: int, available_n_clusters: int):
    """A cluster count below the design is insufficient, and the detectable target uses that cap."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=available_n,
        available_nonnull_n=available_n,
        available_n_clusters=available_n_clusters,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)
    # The usable sample is the available clusters at this average size. Fitting every
    # non-null unit into that cluster count would require a larger average.
    achievable_n = available_n_clusters * 30
    expected_result = solve_for_mde_cluster_impl(metric=metric, desired_n=achievable_n, n_arms=2)
    units_only_result = solve_for_mde_cluster_impl(metric=metric, desired_n=available_n, n_arms=2)

    assert result.num_clusters_total == 24
    assert result.target_n == 720
    assert result.sufficient_n is False
    assert expected_result.target_possible is not None
    assert expected_result.pct_change_possible is not None
    assert result.target_possible == pytest.approx(expected_result.target_possible)
    assert units_only_result.target_possible is not None
    assert result.target_possible is not None
    assert result.target_possible > units_only_result.target_possible

    assert result.msg is not None
    assert result.msg.type == MetricPowerAnalysisMessageType.INSUFFICIENT
    msg_values = result.msg.values  # noqa: PD011
    assert msg_values is not None
    assert msg_values["available_n_clusters"] == available_n_clusters
    assert msg_values["additional_clusters_needed"] == result.num_clusters_total - available_n_clusters
    assert msg_values["pct_change_possible"] == round(expected_result.pct_change_possible, 4)
    assert "not enough clusters" in result.msg.msg
    assert "not enough non-null valued units" not in result.msg.msg
    assert result.msg.msg == result.msg.source_msg.format_map(msg_values)


@pytest.mark.parametrize(
    ("available_n_clusters", "avg_cluster_size", "floored_product"),
    [
        # 60 rows in 11 clusters: floor(11 * (60 / 11)) is 59, round() is 60.
        pytest.param(11, 60 / 11, 59, id="uneven_mean"),
        pytest.param(10, 6.0, 60, id="exact_divisor"),
    ],
)
def test_solve_for_sample_size_cluster_short_on_units_and_clusters_uses_units_message_in_a_tie(
    available_n_clusters: int,
    avg_cluster_size: float,
    floored_product: int,
):
    """Short unit and cluster counts use the units message when the cluster cap rounds to the unit count."""
    assert math.floor(available_n_clusters * avg_cluster_size) == floored_product
    assert round(available_n_clusters * avg_cluster_size) == 60

    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=60,
        available_nonnull_n=60,
        available_n_clusters=available_n_clusters,
        icc=0.15,
        avg_cluster_size=avg_cluster_size,
        cv=0.0,
    )
    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.sufficient_n is False
    assert result.target_n is not None
    assert result.target_n > 60
    assert result.num_clusters_total is not None
    assert result.num_clusters_total > available_n_clusters
    assert result.msg is not None
    msg_values = result.msg.values  # noqa: PD011
    assert msg_values is not None
    assert msg_values["additional_n_needed"] == result.target_n - 60
    assert "not enough non-null valued units" in result.msg.msg
    assert "additional_clusters_needed" not in msg_values
    assert "not enough clusters" not in result.msg.msg


def test_solve_for_sample_size_cluster_decrease_target_message():
    """The cluster insufficient-n message reports the bound in the requested (downward) direction."""
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=90,
        metric_stddev=20,
        available_n=200,
        available_nonnull_n=200,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.sufficient_n is False
    # Fixed field semantics: positive lift in target_possible, decrease in _lower.
    assert result.target_possible is not None
    assert result.target_possible > 100
    assert result.target_possible_lower is not None
    assert result.target_possible_lower < 100
    assert result.pct_change_possible_lower is not None
    # The message follows the requested direction (a decrease).
    assert result.msg is not None
    msg_values = result.msg.values  # noqa: PD011
    assert msg_values is not None
    assert msg_values["pct_change_possible"] == round(result.pct_change_possible_lower, 4)


def test_solve_for_sample_size_cluster_possible_target_uses_cluster_mde():
    """Test that the cluster-level possible target is used (not individual) when there is insufficient sample size."""
    desired_n = 100
    metric = DesignSpecMetric(
        field_name="reading_score",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=desired_n,
        available_nonnull_n=100,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)
    expected_result = solve_for_mde_cluster_impl(
        metric=metric,
        desired_n=desired_n,
        n_arms=2,
    )
    individual_target_possible = solve_for_mde_individual_impl(
        metric=metric,
        desired_n=desired_n,
        n_arms=2,
    ).target_possible

    assert result.sufficient_n is False
    assert result.target_possible == pytest.approx(expected_result.target_possible)
    assert result.pct_change_possible == pytest.approx(expected_result.pct_change_possible)
    assert result.target_possible is not None
    assert individual_target_possible is not None
    assert result.target_possible > individual_target_possible
    assert result.msg is not None
    assert result.msg.type == MetricPowerAnalysisMessageType.INSUFFICIENT


def test_solve_for_sample_size_cluster_no_clustering():
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=1000,
        available_nonnull_n=1000,
        icc=0.0,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.design_effect == 1.0
    assert result.num_clusters_total == 6
    assert result.clusters_per_arm == [3, 3]
    assert result.effective_sample_size == result.target_n


def test_solve_for_sample_size_cluster_unbalanced():
    metric = DesignSpecMetric(
        field_name="conversion",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=2000,
        available_nonnull_n=2000,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2, arm_weights=[20, 80])

    assert result.clusters_per_arm == [8, 29]
    assert result.n_per_arm == [240, 870]
    assert result.num_clusters_total == sum(result.clusters_per_arm)
    assert result.target_n == sum(result.n_per_arm)


def test_solve_for_sample_size_cluster_three_arms():
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=2000,
        available_nonnull_n=2000,
        icc=0.15,
        avg_cluster_size=30,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=3)

    assert result.clusters_per_arm == [12, 12, 12]
    assert result.n_per_arm == [360, 360, 360]
    assert result.num_clusters_total == sum(result.clusters_per_arm)
    assert result.target_n == sum(result.n_per_arm)


def test_solve_for_sample_size_cluster_binary_metric():
    metric = DesignSpecMetric(
        field_name="conversion",
        metric_type=MetricType.BINARY,
        metric_baseline=0.10,
        metric_target=0.15,
        available_n=5000,
        available_nonnull_n=5000,
        icc=0.05,
        avg_cluster_size=50,
        cv=0.0,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.clusters_per_arm == [47, 47]
    assert result.n_per_arm == [2350, 2350]
    assert result.num_clusters_total == sum(result.clusters_per_arm)
    assert result.target_n == sum(result.n_per_arm)
    assert result.design_effect == pytest.approx(3.45)  # 1 + (50-1)*0.05


def test_solve_for_sample_size_cluster_high_icc():
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=2000,
        available_nonnull_n=2000,
    )

    result_low = solve_for_sample_size_cluster(
        metric=metric.model_copy(update={"icc": 0.05, "avg_cluster_size": 30, "cv": 0.0}),
        n_arms=2,
    )

    result_high = solve_for_sample_size_cluster(
        metric=metric.model_copy(update={"icc": 0.30, "avg_cluster_size": 30, "cv": 0.0}),
        n_arms=2,
    )

    assert result_low.num_clusters_total == 12
    assert result_high.num_clusters_total == 42
    assert result_low.design_effect is not None
    assert result_high.design_effect is not None
    assert result_high.design_effect > result_low.design_effect


def test_solve_for_sample_size_cluster_cv_increases_clusters():
    """Test that higher CV requires more clusters."""
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=5000,
        available_nonnull_n=5000,
    )

    result_low_cv = solve_for_sample_size_cluster(
        metric=metric.model_copy(update={"icc": 0.15, "avg_cluster_size": 30, "cv": 0.3}),
        n_arms=2,
    )

    result_high_cv = solve_for_sample_size_cluster(
        metric=metric.model_copy(update={"icc": 0.15, "avg_cluster_size": 30, "cv": 2.0}),
        n_arms=2,
    )

    assert result_low_cv.design_effect == pytest.approx(5.755, rel=0.01)  # 1 + 0.15*[(29) + 30*0.09]
    assert result_high_cv.design_effect == pytest.approx(23.35, rel=0.01)  # 1 + 0.15*[(29) + 30*4]
    assert result_low_cv.design_effect is not None
    assert result_high_cv.design_effect is not None
    assert result_high_cv.design_effect > result_low_cv.design_effect

    assert result_low_cv.num_clusters_total is not None
    assert result_high_cv.num_clusters_total is not None
    ratio = result_high_cv.num_clusters_total / result_low_cv.num_clusters_total
    assert ratio == pytest.approx(4.06, rel=0.1)


def test_solve_for_sample_size_cluster_cv_affects_all_arms():
    """Test that CV adjustment applies to all arms in multi-arm design."""
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=5000,
        available_nonnull_n=5000,
        icc=0.15,
        avg_cluster_size=30,
        cv=1.2,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=3)

    assert result.metric_spec.cv == 1.2
    assert result.design_effect == pytest.approx(11.83, rel=0.01)  # 1 + 0.15*[(29) + 30*1.44]
    assert result.clusters_per_arm == [26, 26, 26]
    assert result.n_per_arm == [780, 780, 780]
    assert result.num_clusters_total == sum(result.clusters_per_arm)
    assert result.target_n == sum(result.n_per_arm)


@pytest.mark.parametrize(
    ("cv", "expected_warning"),
    [(0, None), (1.0, None), (1.5, "Warning: High cluster size variation (CV=1.50)")],
)
def test_solve_for_sample_size_cluster_cv_warning_message(cv: float, expected_warning: str | None):
    """Test that high CV (>1.0) adds warning to message."""
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_baseline=100,
        metric_target=110,
        metric_stddev=20,
        available_n=2000,
        available_nonnull_n=2000,
        icc=0.15,
        avg_cluster_size=30,
        cv=cv,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    # CV should be stored
    assert result.metric_spec.cv == cv

    assert result.msg is not None
    if expected_warning is not None:
        assert expected_warning in result.msg.msg
    else:
        assert "Warning:" not in result.msg.msg


@pytest.mark.parametrize(("cv", "expected_flag"), [(1.0, False), (1.5, True)])
def test_solve_for_sample_size_cluster_flags_high_cv_without_outcomes(cv: float, expected_flag: bool):
    """High cluster size variation is flagged even when every outcome is null and no sample size can be estimated."""
    metric = DesignSpecMetric(
        field_name="test_metric",
        metric_type=MetricType.NUMERIC,
        metric_pct_change=0.1,
        available_n=1000,
        available_nonnull_n=0,
        icc=0.15,
        avg_cluster_size=30,
        cv=cv,
    )

    result = solve_for_sample_size_cluster(metric=metric, n_arms=2)

    assert result.target_n is None
    assert result.msg is not None
    assert result.msg.high_cluster_variation is expected_flag
