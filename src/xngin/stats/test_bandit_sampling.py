import numpy as np
import pytest
from pydantic import TypeAdapter

from xngin.apiserver.limits import TOP_TWO_BETA, TOP_TWO_MIN_ARMS
from xngin.apiserver.routers.common_api_types import DesignSpec
from xngin.apiserver.routers.common_enums import (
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
    DEFAULT_LLHOOD_SD,
    MIN_DEGREES_OF_FREEDOM_FOR_FIT,
    OutcomeSums,
    _update_arm_normal,  # noqa: PLC2701
    choose_arm,
    estimate_llhood_sd,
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

    In production sigma is re-estimated before each update, so batched and one-at-a-time results differ by design.
    """
    rng = np.random.default_rng(0)
    contexts = rng.normal(size=(4, 2))
    rewards = rng.normal(size=4)
    llhood_sd = 0.7
    prior_mu = np.zeros(2)
    prior_covariance = np.eye(2)

    batched = _update_arm_normal(
        current_mu=prior_mu,
        current_covariance=prior_covariance,
        rewards=rewards,
        llhood_sd=llhood_sd,
        contexts=contexts,
    )

    mu, covariance = prior_mu, prior_covariance
    for i in range(len(rewards)):
        step = _update_arm_normal(
            current_mu=mu,
            current_covariance=covariance,
            rewards=rewards[i : i + 1],
            llhood_sd=llhood_sd,
            contexts=contexts[i : i + 1],
        )
        mu, covariance = np.asarray(step.mu), np.asarray(step.covariance)

    np.testing.assert_allclose(np.asarray(batched.mu), mu)
    np.testing.assert_allclose(np.asarray(batched.covariance), covariance)


@pytest.mark.parametrize(
    ("degrees_of_freedom", "uses_fit"),
    [(MIN_DEGREES_OF_FREEDOM_FOR_FIT - 1, False), (MIN_DEGREES_OF_FREEDOM_FOR_FIT, True)],
)
def test_estimate_llhood_sd_switches_from_given_parameters_to_fit(degrees_of_freedom, uses_fit):
    rng = np.random.default_rng(0)
    num_outcomes = degrees_of_freedom + 3
    contexts = rng.normal(size=(num_outcomes, 3))
    outcomes = contexts @ [1.0, 2.0, -1.0] + rng.normal(scale=2.0, size=num_outcomes)
    given_parameters = np.array([10.0, 0.0, 5.0])
    parameters = np.linalg.lstsq(contexts, outcomes)[0] if uses_fit else given_parameters
    expected = np.sqrt(np.sum((outcomes - contexts @ parameters) ** 2) / degrees_of_freedom)
    sums = OutcomeSums.from_outcomes(outcomes, contexts)
    assert estimate_llhood_sd(given_parameters, sums) == pytest.approx(expected)


def test_estimate_llhood_sd_fit_handles_collinear_contexts():
    outcomes = np.random.default_rng(0).normal(loc=5.0, size=40)
    sums = OutcomeSums.from_outcomes(outcomes, np.array([[1.0, 2.0]] * 40))
    expected = np.sqrt(np.sum((outcomes - outcomes.mean()) ** 2) / (40 - 2))
    assert estimate_llhood_sd(np.zeros(2), sums) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("parameters", "outcomes", "contexts"),
    [
        pytest.param([0.0], [3.0], [[1.0]], id="one-outcome"),
        pytest.param([0.0, 0.0], [3.0, 7.0], [[1.0, 0.5], [1.0, 2.0]], id="as-many-contexts-as-outcomes"),
        pytest.param([0.1], [0.1] * 7, [[1.0]] * 7, id="outcomes-match-parameters"),
        pytest.param([0.0], [0.0] * 5, [[1.0]] * 5, id="all-zero"),
    ],
)
def test_estimate_llhood_sd_falls_back_to_default(parameters, outcomes, contexts):
    sums = OutcomeSums.from_outcomes(np.array(outcomes), np.array(contexts))
    assert estimate_llhood_sd(np.array(parameters), sums) == DEFAULT_LLHOOD_SD


@pytest.mark.parametrize("from_initial_prior", [False, True])
def test_update_arm_normal_normal_starting_parameters(from_initial_prior):
    """from_initial_prior picks the starting parameters; the given llhood_sd is used either way."""
    experiment = make_experiment_table(
        experiment_type=ExperimentsType.CMAB_ONLINE, prior_type=PriorTypes.NORMAL, reward_type=LikelihoodTypes.NORMAL
    )
    arm = experiment.arms[0]
    assert arm.mu_init is not None
    assert arm.sigma_init is not None
    # Parameters left by earlier updates.
    arm.mu, arm.covariance = [3.0, 1.0], [[0.2, 0.0], [0.0, 0.1]]
    outcomes = [2.0, 7.0, 4.0]
    contexts = [[0.0, 1.5], [1.0, -0.5], [1.0, 2.0]]

    expected = _update_arm_normal(
        current_mu=np.full(2, arm.mu_init) if from_initial_prior else np.array(arm.mu),
        current_covariance=np.eye(2) * arm.sigma_init if from_initial_prior else np.array(arm.covariance),
        rewards=np.array(outcomes),
        llhood_sd=2.5,
        contexts=np.array(contexts),
    )
    result = update_arm(experiment, arm, outcomes, contexts, llhood_sd=2.5, from_initial_prior=from_initial_prior)
    assert result == expected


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
