"""Portfolio optimisers (long-only, fully invested).  Each function documents its optimality
condition; ``tests/test_optimizers.py`` checks those conditions numerically."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _constraints(n: int, cap: float):
    return [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}], [(0.0, cap)] * n


def min_variance(S: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """argmin w'Sw  s.t. sum w = 1, 0 <= w <= cap.

    Unconstrained solution: w = S^-1 1 / (1' S^-1 1).  With w >= 0 the KKT conditions are
    (Sw)_i = lambda for w_i > 0 and (Sw)_i >= lambda for w_i = 0 (every excluded asset would add at
    least as much marginal risk as the common level)."""
    n = len(S)
    cons, bnds = _constraints(n, cap)
    r = minimize(lambda w: w @ S @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * S @ w, bounds=bnds,
                 constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-14})
    return _clean(r.x, cap)


def min_variance_unconstrained(S: np.ndarray) -> np.ndarray:
    """Closed form w = S^-1 1 / (1' S^-1 1); shorts allowed (not available for Indian delivery trades;
    included to show how much work the long-only constraint does against estimation error)."""
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def _clean(w: np.ndarray, cap: float) -> np.ndarray:
    w = np.clip(w, 0.0, cap)
    w[w < 1e-8] = 0.0
    return w / w.sum()


def max_sharpe(mu: np.ndarray, S: np.ndarray, rf: float = 0.0, cap: float = 1.0) -> np.ndarray:
    """argmax (mu'w - rf) / sqrt(w'Sw), long-only, fully invested.

    With no cap this is convex after the substitution y = w / (m'w), m = mu - rf:
        min y'Sy  s.t.  m'y = 1, y >= 0,    w = y / sum(y)
    (Sharpe is scale-free, so fixing m'y = 1 loses nothing.)  If no asset has mu > rf there is no
    positive-Sharpe portfolio; we then return the minimum-variance portfolio."""
    n = len(S)
    m = mu - rf
    if not np.any(m > 0):
        return min_variance(S, cap)
    if cap >= 1.0:
        cons = [{"type": "eq", "fun": lambda y: m @ y - 1.0, "jac": lambda y: m}]
        y0 = np.where(m > 0, 1.0 / m.clip(1e-12).sum(), 0.0)
        r = minimize(lambda y: y @ S @ y, y0, jac=lambda y: 2 * S @ y, bounds=[(0.0, None)] * n,
                     constraints=cons, method="SLSQP", options={"maxiter": 800, "ftol": 1e-14})
        y = np.clip(r.x, 0.0, None)
        return _clean(y / y.sum(), 1.0)
    cons, bnds = _constraints(n, cap)

    def f(w):
        s = np.sqrt(w @ S @ w)
        return -(m @ w) / s

    def g(w):
        s = np.sqrt(w @ S @ w)
        return -(m / s - (m @ w) * (S @ w) / s ** 3)
    r = minimize(f, np.full(n, 1.0 / n), jac=g, bounds=bnds, constraints=cons, method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-14})
    return _clean(r.x, cap)


def mean_variance(mu: np.ndarray, S: np.ndarray, delta: float, cap: float = 1.0) -> np.ndarray:
    """argmax mu'w - (delta/2) w'Sw, long-only, fully invested.  delta is risk aversion.

    The objective is divided by a positive scale before it reaches the solver (same minimiser): with
    delta = 1e6 an unscaled objective makes SLSQP's tolerances meaningless and it stalls at the start."""
    n = len(S)
    cons, bnds = _constraints(n, cap)
    s = max(delta * float(np.abs(S).max()), float(np.abs(mu).max()), 1e-12)
    r = minimize(lambda w: (-(mu @ w) + 0.5 * delta * w @ S @ w) / s, np.full(n, 1.0 / n),
                 jac=lambda w: (-mu + delta * S @ w) / s, bounds=bnds, constraints=cons,
                 method="SLSQP", options={"maxiter": 500, "ftol": 1e-15})
    return _clean(r.x, cap)


def risk_parity(S: np.ndarray, budget: np.ndarray | None = None, tol: float = 1e-12) -> np.ndarray:
    """Equal-risk-contribution weights (or any risk budget b, sum b = 1), long-only.

    Risk contribution of i is RC_i = w_i (Sw)_i / sqrt(w'Sw).  ERC means RC_i = b_i sqrt(w'Sw).
    Spinu (2013): the unique positive solution of
            min_y  1/2 y'Sy - sum_i b_i log y_i          (strictly convex)
    satisfies y_i (Sy)_i = b_i, so w = y / sum(y) has exactly the budgeted contributions.
    Newton's method with backtracking on a log-barrier objective."""
    n = len(S)
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, float) / np.sum(budget)
    y = np.sqrt(b) / np.sqrt(np.diag(S))                 # start where each asset's own risk matches b
    def obj(y):
        return 0.5 * y @ S @ y - b @ np.log(y)
    for _ in range(200):
        g = S @ y - b / y
        if np.linalg.norm(g) < tol:
            break
        H = S + np.diag(b / y ** 2)
        d = -np.linalg.solve(H, g)
        t = 1.0
        while np.any(y + t * d <= 0) or obj(y + t * d) > obj(y) + 1e-4 * t * (g @ d):
            t *= 0.5
            if t < 1e-14:
                break
        y = y + t * d
    return y / y.sum()


def risk_contributions(w: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Fractional risk contributions (sum to 1)."""
    m = w * (S @ w)
    return m / m.sum()


def implied_returns(S: np.ndarray, w_mkt: np.ndarray, delta: float) -> np.ndarray:
    """Reverse optimisation: the returns that make w_mkt optimal for an unconstrained investor,
    pi = delta * S * w_mkt."""
    return delta * S @ w_mkt


def black_litterman(S: np.ndarray, w_mkt: np.ndarray, P: np.ndarray, q: np.ndarray, *,
                    delta: float = 2.5, tau: float = 0.05, omega: np.ndarray | None = None,
                    confidence: float = 1.0) -> np.ndarray:
    """Posterior expected returns.

    Prior   mu ~ N(pi, tau S),   pi = delta S w_mkt.
    Views   P mu = q + e,        e ~ N(0, Omega).
    Posterior mean (precision-weighted average of prior and views):
        mu_BL = [(tau S)^-1 + P' Omega^-1 P]^-1 [(tau S)^-1 pi + P' Omega^-1 q]
    Default Omega = diag(P (tau S) P') / confidence (He & Litterman): each view is as uncertain as
    the prior is about that portfolio, divided by ``confidence``; confidence -> 0 gives pi back."""
    pi = implied_returns(S, w_mkt, delta)
    tS = tau * S
    if omega is None:
        omega = np.diag(np.diag(P @ tS @ P.T)) / confidence
    A = np.linalg.inv(tS)
    Oi = np.linalg.inv(omega)
    lhs = A + P.T @ Oi @ P
    rhs = A @ pi + P.T @ Oi @ q
    return np.linalg.solve(lhs, rhs)
