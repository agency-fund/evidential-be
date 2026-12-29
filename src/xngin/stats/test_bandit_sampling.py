import logging
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import TypeAdapter

from xngin.apiserver.limits import TOP_TWO_BETA, TOP_TWO_MIN_ARMS
from xngin.apiserver.routers.common_api_types import DesignSpec
from xngin.apiserver.routers.common_enums import (
    ContextLinkFunctions,
    ExperimentState,
    ExperimentsType,
    LikelihoodTypes,
    PriorTypes,
    UpdateTypeBeta,
)
from xngin.apiserver.routers.experiments.test_experiments_common import make_createexperimentrequest_json
from xngin.apiserver.sqla import tables
from xngin.apiserver.storage.storage_format_converters import ExperimentStorageConverter
from xngin.stats.bandit_sampling import (
    _update_arm_laplace,  # noqa: PLC2701
    _update_arm_normal,  # noqa: PLC2701
    choose_arm,
    update_arm,
)


def make_experiment_table(
    experiment_type: ExperimentsType,
    prior_type: PriorTypes,
    reward_type: LikelihoodTypes,
    num_arms: int = 2,
) -> tables.Experiment:
    request = make_createexperimentrequest_json(
        experiment_type=experiment_type,
        prior_type=prior_type,
        reward_type=reward_type,
        num_arms=num_arms,
    )
    design_spec: DesignSpec = TypeAdapter(DesignSpec).validate_python(request["design_spec"])
    experiment_converter = ExperimentStorageConverter.init_from_components(
        datasource_id="ds_id",
        organization_id="org_id",
        design_spec=design_spec,
        state=ExperimentState.COMMITTED,
        stopped_assignments_at=None,
        stopped_assignments_reason=None,
    )
    fake_experiment = experiment_converter.get_experiment()
    # Add fake ids to the arms
    for i, arm in enumerate(fake_experiment.arms):
        arm.id = f"arm_{i}"

    return fake_experiment


def test_check_arm_draw_is_reproducible():
    beta_binom_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.BETA, reward_type=LikelihoodTypes.BERNOULLI
    )
    arm1 = choose_arm(experiment=beta_binom_experiment, random_state=0)
    arm2 = choose_arm(experiment=beta_binom_experiment, random_state=0)
    assert arm1.id == arm2.id

    normal_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.BERNOULLI
    )
    arm1 = choose_arm(experiment=normal_experiment, random_state=66)
    arm2 = choose_arm(experiment=normal_experiment, random_state=66)
    assert arm1.id == arm2.id


def test_check_arm_drawn_correctly():
    # Test for Beta prior
    beta_binom_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.BETA, reward_type=LikelihoodTypes.BERNOULLI
    )
    beta_binom_experiment.arms[0].id = "abcd"
    beta_binom_experiment.arms[1].id = "bcde"
    sorted_beta_binom_arms = sorted(beta_binom_experiment.arms, key=lambda arm: arm.id)
    arm = choose_arm(experiment=beta_binom_experiment, random_state=0)
    assert arm.id == sorted_beta_binom_arms[0].id

    # Test for Normal prior
    normal_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.BERNOULLI
    )
    normal_experiment.arms[0].id = "abcd"
    normal_experiment.arms[1].id = "bcde"
    sorted_normal_arms = sorted(normal_experiment.arms, key=lambda arm: arm.id)
    arm = choose_arm(experiment=normal_experiment, random_state=66)
    assert arm.id == sorted_normal_arms[0].id


def test_update_arm():
    # Test for Beta-binom experiments
    beta_binom_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.BETA, reward_type=LikelihoodTypes.BERNOULLI
    )
    arm = choose_arm(experiment=beta_binom_experiment, random_state=42)
    alpha, beta = update_arm(experiment=beta_binom_experiment, arm_to_update=arm, outcomes=[0.0])

    assert arm.alpha is not None and arm.beta is not None
    assert float(arm.alpha) == alpha
    assert float(arm.beta + 1) == beta

    # Test for Normal prior with binary outcomes
    normal_binary_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.BERNOULLI
    )
    arm = choose_arm(experiment=normal_binary_experiment, random_state=42)
    mu, covariance = update_arm(experiment=normal_binary_experiment, arm_to_update=arm, outcomes=[0.0])
    assert arm.mu != mu
    assert arm.covariance != covariance

    # Test for Normal prior with real-valued outcomes
    normal_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE,
        prior_type=PriorTypes.NORMAL,
        reward_type=LikelihoodTypes.NORMAL,
    )
    arm = choose_arm(experiment=normal_experiment, random_state=42)
    mu, covariance = update_arm(experiment=normal_experiment, arm_to_update=arm, outcomes=[0.0])
    assert arm.mu != mu
    assert arm.covariance != covariance


# --- Top-Two Thompson Sampling tests ---

N_DRAWS = 200
EXPECTED_CHALLENGER_RATE = 1 - TOP_TWO_BETA


def _make_many_arm_experiment(
    n_arms: int,
    prior_type: PriorTypes,
    reward_type: LikelihoodTypes,
    experiment_type: ExperimentsType = ExperimentsType.MAB_ONLINE,
) -> tables.Experiment:
    """Create an experiment with N arms, reusing make_experiment_table."""
    return make_experiment_table(
        experiment_type=experiment_type,
        prior_type=prior_type,
        reward_type=reward_type,
        num_arms=n_arms,
    )


def test_top_two_returns_valid_arm_for_all_prior_types():
    """With ≥5 arms, Top-Two TS returns an arm that belongs to the experiment."""
    for prior, reward in [
        (PriorTypes.BETA, LikelihoodTypes.BERNOULLI),
        (PriorTypes.NORMAL, LikelihoodTypes.NORMAL),
        (PriorTypes.NORMAL, LikelihoodTypes.BERNOULLI),
    ]:
        experiment = _make_many_arm_experiment(TOP_TWO_MIN_ARMS, prior, reward)
        arm = choose_arm(experiment=experiment, random_state=42)
        assert arm.id in {a.id for a in experiment.arms}


def test_top_two_sometimes_picks_challenger():
    """Top-Two TS should explore challengers even when one arm dominates.

    With 6 arms (≥5, so Top-Two is active) and arm_0 having alpha=1000,
    Top-Two should pick a challenger at roughly (1 - TOP_TWO_BETA) rate.
    """
    experiment = _make_many_arm_experiment(6, PriorTypes.BETA, LikelihoodTypes.BERNOULLI)
    # Reset all arms to uniform, then make arm_0 dominant
    for arm in experiment.arms:
        arm.alpha, arm.beta = 1.0, 1.0
    experiment.arms[0].alpha = 1000.0

    selections = [choose_arm(experiment=experiment, random_state=s).id for s in range(N_DRAWS)]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate == pytest.approx(EXPECTED_CHALLENGER_RATE, abs=0.05)


def test_below_threshold_barely_explores_with_dominant_arm():
    """With <5 arms, regular TS is used — a dominant arm should win almost always.

    Same dominant prior as above, but with 4 arms (below Top-Two threshold).
    Regular TS with alpha=1000 vs Beta(1,1) picks the dominant arm nearly
    every time — challenger rate should be close to 0, not TOP_TWO_BETA.
    """
    experiment = _make_many_arm_experiment(TOP_TWO_MIN_ARMS - 1, PriorTypes.BETA, LikelihoodTypes.BERNOULLI)
    for arm in experiment.arms:
        arm.alpha, arm.beta = 1.0, 1.0
    experiment.arms[0].alpha = 1000.0

    selections = [choose_arm(experiment=experiment, random_state=s).id for s in range(N_DRAWS)]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate < EXPECTED_CHALLENGER_RATE / 2


def test_top_two_sometimes_picks_challenger_normal_mab():
    """Top-Two TS for Normal-Normal MAB should explore challengers when one arm dominates."""
    experiment = _make_many_arm_experiment(6, PriorTypes.NORMAL, LikelihoodTypes.NORMAL)
    for arm in experiment.arms:
        arm.mu, arm.covariance = [0.0], [[1.0]]
    experiment.arms[0].mu = [1000.0]

    selections = [choose_arm(experiment=experiment, random_state=s).id for s in range(N_DRAWS)]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate == pytest.approx(EXPECTED_CHALLENGER_RATE, abs=0.05)


def test_below_threshold_barely_explores_with_dominant_arm_normal_mab():
    """With <5 arms and Normal-Normal MAB, regular TS picks the dominant arm nearly every time."""
    experiment = _make_many_arm_experiment(TOP_TWO_MIN_ARMS - 1, PriorTypes.NORMAL, LikelihoodTypes.NORMAL)
    for arm in experiment.arms:
        arm.mu, arm.covariance = [0.0], [[1.0]]
    experiment.arms[0].mu = [1000.0]

    selections = [choose_arm(experiment=experiment, random_state=s).id for s in range(N_DRAWS)]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate < EXPECTED_CHALLENGER_RATE / 2


def test_top_two_sometimes_picks_challenger_cmab():
    """Top-Two TS for Normal-Normal CMAB should explore challengers when one arm dominates."""
    experiment = _make_many_arm_experiment(
        6, PriorTypes.NORMAL, LikelihoodTypes.NORMAL, experiment_type=ExperimentsType.CMAB_ONLINE
    )
    context_len = len(experiment.contexts)
    for arm in experiment.arms:
        arm.mu = [0.0] * context_len
        arm.covariance = [[1.0 if i == j else 0.0 for j in range(context_len)] for i in range(context_len)]
    experiment.arms[0].mu = [1000.0] * context_len

    context_vals = [1.0] * context_len
    selections = [
        choose_arm(experiment=experiment, sorted_context_vals=context_vals, random_state=s).id for s in range(N_DRAWS)
    ]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate == pytest.approx(EXPECTED_CHALLENGER_RATE, abs=0.05)


def test_below_threshold_barely_explores_with_dominant_arm_cmab():
    """With <5 arms and Normal-Normal CMAB, regular TS picks the dominant arm nearly every time."""
    experiment = _make_many_arm_experiment(
        TOP_TWO_MIN_ARMS - 1,
        PriorTypes.NORMAL,
        LikelihoodTypes.NORMAL,
        experiment_type=ExperimentsType.CMAB_ONLINE,
    )
    context_len = len(experiment.contexts)
    for arm in experiment.arms:
        arm.mu = [0.0] * context_len
        arm.covariance = [[1.0 if i == j else 0.0 for j in range(context_len)] for i in range(context_len)]
    experiment.arms[0].mu = [1000.0] * context_len

    context_vals = [1.0] * context_len
    selections = [
        choose_arm(experiment=experiment, sorted_context_vals=context_vals, random_state=s).id for s in range(N_DRAWS)
    ]
    challenger_rate = sum(1 for s in selections if s != "arm_0") / N_DRAWS
    assert challenger_rate < EXPECTED_CHALLENGER_RATE / 2


def test_update_arm_beta_binomial_counts_batched_rewards():
    """Each 1 adds to alpha and each 0 adds to beta."""
    beta_binom_experiment = make_experiment_table(
        experiment_type=ExperimentsType.MAB_ONLINE, prior_type=PriorTypes.BETA, reward_type=LikelihoodTypes.BERNOULLI
    )
    arm_to_update = beta_binom_experiment.arms[0]
    assert arm_to_update.alpha is not None
    assert arm_to_update.beta is not None
    result = update_arm(experiment=beta_binom_experiment, arm_to_update=arm_to_update, outcomes=[1.0, 0.0, 1.0, 1.0])
    assert isinstance(result, UpdateTypeBeta)
    assert result.alpha == arm_to_update.alpha + 3
    assert result.beta == arm_to_update.beta + 1


def test_update_arm_normal_batch_matches_sequential_updates():
    """For a fixed likelihood sigma, updating on T rewards at once equals updating one reward at a time.

    Calls _update_arm_normal directly: update_arm estimates sigma from the batch's rewards, so its batched and
    one-at-a-time results differ by design.
    """
    rng = np.random.default_rng(0)
    contexts = rng.normal(size=(4, 2))
    rewards = rng.normal(size=4)
    llhood_sigma = 0.7
    prior_mu = np.zeros(2)
    prior_covariance = np.eye(2)

    batched = _update_arm_normal(
        current_mu=prior_mu,
        current_covariance=prior_covariance,
        rewards=rewards,
        llhood_sigma=llhood_sigma,
        contexts=contexts,
    )

    mu, covariance = prior_mu, prior_covariance
    for i in range(len(rewards)):
        step = _update_arm_normal(
            current_mu=mu,
            current_covariance=covariance,
            rewards=rewards[i : i + 1],
            llhood_sigma=llhood_sigma,
            contexts=contexts[i : i + 1],
        )
        mu, covariance = np.asarray(step.mu), np.asarray(step.covariance)

    np.testing.assert_allclose(np.asarray(batched.mu), mu)
    np.testing.assert_allclose(np.asarray(batched.covariance), covariance)


def test_update_arm_normal_rejects_mismatched_context_shape():
    cmab_experiment = make_experiment_table(
        experiment_type=ExperimentsType.CMAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.NORMAL
    )
    arm_to_update = cmab_experiment.arms[0]
    with pytest.raises(ValueError, match="Context has unexpected dimensions"):
        update_arm(experiment=cmab_experiment, arm_to_update=arm_to_update, outcomes=[0.0], contexts=[[1.0] * 3])


def test_sample_normal_rejects_mismatched_context_shape():
    cmab_experiment = make_experiment_table(
        experiment_type=ExperimentsType.CMAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.NORMAL
    )

    with pytest.raises(ValueError, match="Context has unexpected dimensions"):
        choose_arm(experiment=cmab_experiment, sorted_context_vals=[1.0] * 3)


def test_update_arm_rejects_mismatched_outcomes_and_contexts():
    experiment = make_experiment_table(
        experiment_type=ExperimentsType.CMAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.NORMAL
    )
    with pytest.raises(ValueError, match="Number of context and outcome values do not match"):
        update_arm(experiment=experiment, arm_to_update=experiment.arms[0], outcomes=[1.0, 0.0], contexts=[[1.0]])


def _laplace(
    mu: np.ndarray, covariance: np.ndarray, rewards: np.ndarray, contexts: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    result = _update_arm_laplace(
        current_mu=mu,
        current_covariance=covariance,
        rewards=rewards,
        contexts=contexts,
        link_function=ContextLinkFunctions.LOGISTIC,
        reward_likelihood=LikelihoodTypes.BERNOULLI,
        prior_type=PriorTypes.NORMAL,
    )
    return np.asarray(result.mu), np.asarray(result.covariance)


@pytest.mark.parametrize(
    ("contexts", "rewards", "expected_mu", "expected_covariance"),
    [
        (
            np.array([[1.0, 0.5], [1.0, -1.0], [1.0, 2.0], [1.0, 0.0], [1.0, -0.5], [1.0, 1.5]]),
            np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            np.array([-0.230212218752, 1.106551641438]),
            np.array([[0.478485936378, -0.068881711727], [-0.068881711727, 0.496392696291]]),
        ),
        (
            None,
            np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
            np.array([0.253993428929, 0.253993428929]),
            np.array([[0.631079073918, -0.368920926082], [-0.368920926082, 0.631079073918]]),
        ),
    ],
)
def test_laplace_contextual_matches_precomputed(contexts, rewards, expected_mu, expected_covariance):
    """Expected values: posterior mode and inverse Hessian, computed with Newton's method outside this module."""
    # contexts and rewards are now passed as parameters, no need to redefine them

    mu, covariance = _laplace(np.zeros(2), np.eye(2), rewards, contexts)

    np.testing.assert_allclose(mu, expected_mu, atol=1e-5)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-5)


def test_laplace_falls_back_to_prior_when_optimizer_fails(monkeypatch, caplog):
    prior_mu, prior_covariance = np.array([0.1, -0.3]), np.array([[1.0, 0.2], [0.2, 1.5]])
    monkeypatch.setattr(
        "xngin.stats.bandit_sampling.minimize",
        lambda *args, **kwargs: SimpleNamespace(success=False, x=np.array([99.0, 99.0]), message="fake failure"),
    )

    with caplog.at_level(logging.WARNING):
        mu, covariance = _laplace(prior_mu, prior_covariance, np.array([1.0, 0.0]), np.ones((2, 2)))

    np.testing.assert_array_equal(mu, prior_mu)
    np.testing.assert_array_equal(covariance, prior_covariance)
    assert "did not converge" in caplog.text
