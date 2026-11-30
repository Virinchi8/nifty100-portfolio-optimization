"""Covariance estimators.

Sample covariance of N assets from T observations has N(N+1)/2 free parameters.  With N = 100 and
T = 252 that is 5,050 numbers from 25,200 observations, so the estimate is noisy and its smallest
eigenvalues are far too small.  A minimum-variance optimiser *looks for* those directions, so it
amplifies the noise.  Shrinkage pulls the estimate toward a well-conditioned target."""
from __future__ import annotations

import numpy as np


def demean(R: np.ndarray) -> np.ndarray:
    return R - R.mean(axis=0, keepdims=True)


def sample_cov(R: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance (divide by T-1).  R is (T, N) returns."""
    X = demean(R)
    return X.T @ X / (X.shape[0] - 1)


def ledoit_wolf(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage toward a scaled identity.  Returns (Sigma_hat, delta).

        S      = X'X / T                         (X demeaned; the MLE scale used in the paper)
        m      = tr(S) / N                       target F = m I
        d2     = ||S - m I||_F^2 / N             how far S is from the target
        b2bar  = (1/T^2) sum_t ||x_t x_t' - S||_F^2 / N     estimation error of S
        b2     = min(b2bar, d2),   delta = b2 / d2
        Sigma  = delta * m I + (1 - delta) * S

    The sum over t is computed without forming T matrices:
        sum_t ||x_t x_t' - S||_F^2 = sum_t ||x_t||^4 - T ||S||_F^2.
    """
    X = demean(R)
    T, N = X.shape
    S = X.T @ X / T
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N
    if d2 <= 0:
        return S.copy(), 0.0
    sq = np.sum(X * X, axis=1)
    b2bar = (np.sum(sq ** 2) - T * np.sum(S * S)) / (T ** 2 * N)
    b2 = min(max(b2bar, 0.0), d2)
    delta = b2 / d2
    return delta * m * np.eye(N) + (1 - delta) * S, float(delta)


def condition_number(S: np.ndarray) -> float:
    w = np.linalg.eigvalsh(S)
    return float(w[-1] / max(w[0], 1e-300))
