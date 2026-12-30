import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import ndtr

from xngin.apiserver.routers.common_api_types import PriorTypes

# We choose 64 nodes for evaluating the Gaussian CDF --
# this approximates the CDF integral almost exactly
_GH_NODES, _GH_WEIGHTS = hermegauss(64)
_GH_WEIGHTS /= np.sqrt(2 * np.pi)


def _prob_each_arm_is_max(mus: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """
    P(arm n has the largest draw) for independent Normal arms, via Gauss-Hermite quadrature.

    prob_n_is_max = \\int dx pdf(x) \\prod_{k \neq n} CDF_k(x)
                  = \\sum_i w_i \\prod_{k \neq n} CDF_k(x_i) <-- Gauss-Hermite quadrature approximation
    """
    # locations for evaluating the Gaussian CDF for each arm and node
    x = mus[:, None, None] + sigmas[:, None, None] * _GH_NODES[None, None, :]
    # cdf for k!=n arm
    cdfs = ndtr((x - mus[None, :, None]) / sigmas[None, :, None])
    idx = np.arange(len(mus))
    cdfs[idx, idx, :] = 1.0
    # product over all other arms' cdfs for each arm and node
    return np.asarray(cdfs.prod(axis=1) @ _GH_WEIGHTS)


def bandit_weights_to_beta_prior(expected_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert bandit weights to Beta prior parameters (alpha, beta) for each arm.

    We simply rescale the alpha parameters based on the expected probabilities and a regularization term.

    Args:
        expected_probabilities (np.ndarray): Array of shape (n_arms,) containing the expected
            probabilities for each arm.

    Returns:
        alpha (np.ndarray): Array of shape (n_arms,) containing the alpha
            parameters for the Beta distribution.
        beta (np.ndarray): Array of shape (n_arms,) containing the beta
            parameters for the Beta distribution.
    """
    normalized_expected_probabilities = np.asarray(expected_probabilities, dtype=np.float64)

    if not math.isclose(expected_probabilities.sum(), 100.0, rel_tol=1e-9):
        raise ValueError("Expected probabilities must sum to 100.")

    normalized_expected_probabilities *= 0.01  # Normalize to sum to 1

    if (
        np.abs(
            (normalized_expected_probabilities.max() - normalized_expected_probabilities.min())
            / (normalized_expected_probabilities.min() + 1e-4)
        )
        < 1e-2
    ).all():
        return np.ones_like(normalized_expected_probabilities), np.ones_like(normalized_expected_probabilities)

    regularization = 1.0 / (10 * (normalized_expected_probabilities.min() + 1e-4))

    alpha_params = regularization * normalized_expected_probabilities
    beta_params = np.ones_like(normalized_expected_probabilities)  # Initialize beta parameters to 1

    return alpha_params, beta_params


def bandit_weights_to_normal_prior(expected_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert bandit weights to Normal prior parameters (mu, sigma) for each arm.

    For multi-dimensional Normal distributions (CMABs), the mean parameters are optimized
    to minimize the squared error between the expected probabilities and the probabilities derived
    from the univariate Normal cdf -- this is a simplification in order to avoid precision errors
    from computing the multivariate Normal cdf.
    As the number of dimensions increases, the approximation diverges from the true probabilities.
    However, this is a reasonable error tolerance for the purposes of setting prior parameters for CMABs.

    We note that the problem is also underdetermined (i.e. N parameters, but only N-1 degrees of freedom,
    because the probabilities must sum to 1). Pinning one of the mu values warps the solution space, so we
    elect to regularize mu values to arrive at an approximate solution instead.

    Args:
        expected_probabilities (np.ndarray): Array of shape (n_arms,) containing the expected
            probabilities for each arm.
    Returns:
        mu (np.ndarray): Array of shape (n_arms,) containing the mean parameters for the Normal
            distribution.
        sigma (np.ndarray): Array of shape (n_arms,) containing the standard deviation parameters
            for the Normal distribution.
    """
    normalized_expected_probabilities = np.asarray(expected_probabilities, dtype=np.float64)

    if not math.isclose(normalized_expected_probabilities.sum(), 100.0, rel_tol=1e-9):
        raise ValueError("Expected probabilities must sum to 100.")

    normalized_expected_probabilities *= 0.01  # Normalize to sum to 1
    sigma_params = np.ones_like(normalized_expected_probabilities)  # Initialize sigma parameters to 1
    mu_params = np.zeros_like(normalized_expected_probabilities)  # Initialize mu parameters to 0

    if (
        np.abs(
            (normalized_expected_probabilities.max() - normalized_expected_probabilities.min())
            / (normalized_expected_probabilities.min() + 1e-4)
        )
        < 1e-2
    ):
        return mu_params, sigma_params

    def objective(mus: np.ndarray) -> float:
        computed_probabilities = _prob_each_arm_is_max(mus, sigma_params)
        return float(np.sum((computed_probabilities - normalized_expected_probabilities) ** 2 + 0.01 * mus**2))

    result = minimize(objective, mu_params)
    return result.x, sigma_params


def convert_arm_weights_to_prior_params(
    arm_weights: list[float], prior_type: PriorTypes
) -> tuple[list[float], list[float]]:
    expected_probabilities = np.array(arm_weights, dtype=np.float64)

    if prior_type == PriorTypes.BETA:
        alpha, beta = bandit_weights_to_beta_prior(expected_probabilities)
        return alpha.tolist(), beta.tolist()
    if prior_type == PriorTypes.NORMAL:
        mu, sigma = bandit_weights_to_normal_prior(expected_probabilities)
        return mu.tolist(), sigma.tolist()
    raise ValueError(f"Unsupported prior type: {prior_type}")
