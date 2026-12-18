"""Summed objectives using ensmallen's in-place gradient convention."""

import numpy as np


def _expit(x):
    # Only the negligible tail may underflow, for either sign of x.
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def linear_obj(params, gradient, X, y):
    """Sum of squared residuals. Scale the vector after the matrix product."""
    residual = X @ params.reshape(-1) - y.reshape(-1)
    gradient[:] = 2.0 * (X.T @ residual)
    return float(residual @ residual)


def logistic_obj(params, gradient, X, y):
    """Negative Bernoulli log likelihood, including at saturated probabilities."""
    eta = X @ params.reshape(-1)
    y = y.reshape(-1)
    gradient[:] = X.T @ (_expit(eta) - y)
    return float(np.logaddexp(0.0, (1.0 - 2.0 * y) * eta).sum())


def poisson_obj(params, gradient, X, y):
    """Negative Poisson log likelihood, omitting the parameter-free constant."""
    eta = X @ params.reshape(-1)
    y = y.reshape(-1)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.exp(eta)
        gradient[:] = X.T @ (mean - y)
        return float(np.sum(mean - y * eta))
