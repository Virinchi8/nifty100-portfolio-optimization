import numpy as np
import pytest
from conftest import random_cov

from portfolio import optimizers as O


def kkt_min_variance(S, w, tol=1e-6):
    g = S @ w
    active = w > 1e-7
    lam = g[active].mean()
    assert np.allclose(g[active], lam, atol=tol)          # equal marginal risk on held names
    assert np.all(g[~active] >= lam - tol)                # excluded names would add at least as much


def test_min_variance_is_feasible_and_satisfies_kkt():
    for seed in range(5):
        S = random_cov(12, seed)
        w = O.min_variance(S)
        assert w.sum() == pytest.approx(1) and (w >= 0).all()
        kkt_min_variance(S, w)


def test_min_variance_matches_closed_form_when_unconstrained_solution_is_positive():
    s = np.array([0.04, 0.09, 0.16, 0.25])
    S = np.diag(s)
    w = O.min_variance(S)
    assert np.allclose(w, (1 / s) / (1 / s).sum(), atol=1e-6)


def test_min_variance_beats_random_portfolios_and_respects_cap():
    S = random_cov(15, 3)
    w = O.min_variance(S)
    rng = np.random.default_rng(0)
    best_random = min(x @ S @ x for x in rng.dirichlet(np.ones(15), size=5000))
    assert w @ S @ w <= best_random + 1e-12
    wc = O.min_variance(S, cap=0.15)
    assert wc.max() <= 0.15 + 1e-9 and wc.sum() == pytest.approx(1)
    assert wc @ S @ wc >= w @ S @ w - 1e-12                # a constraint can only cost variance


def test_max_sharpe_matches_tangency_for_diagonal_covariance():
    s = np.array([0.04, 0.09, 0.16]); S = np.diag(s)
    mu = np.array([0.10, 0.12, 0.15]); rf = 0.04
    w = O.max_sharpe(mu, S, rf)
    t = (mu - rf) / s
    assert np.allclose(w, t / t.sum(), atol=1e-5)


def test_max_sharpe_beats_random_and_handles_no_positive_excess():
    S = random_cov(10, 7); mu = np.random.default_rng(1).normal(0.08, 0.05, 10)
    w = O.max_sharpe(mu, S, 0.04)
    sh = lambda x: (mu @ x - 0.04) / np.sqrt(x @ S @ x)       # noqa: E731
    rng = np.random.default_rng(2)
    assert sh(w) >= max(sh(x) for x in rng.dirichlet(np.ones(10), size=5000)) - 1e-9
    w0 = O.max_sharpe(np.full(10, 0.01), S, 0.04)             # nothing beats the risk-free rate
    assert np.allclose(w0, O.min_variance(S), atol=1e-6)
    wc = O.max_sharpe(mu, S, 0.04, cap=0.2)
    assert wc.max() <= 0.2 + 1e-8 and sh(wc) <= sh(w) + 1e-9


def test_mean_variance_limits():
    S = random_cov(8, 4); mu = np.random.default_rng(3).normal(0.1, 0.05, 8)
    assert np.allclose(O.mean_variance(mu, S, 1e6), O.min_variance(S), atol=1e-3)     # extreme risk aversion
    assert O.mean_variance(mu, S, 1e-6).argmax() == mu.argmax()                        # ignores risk
    assert O.mean_variance(mu, S, 1e-6).max() > 0.99


def test_risk_parity_equalises_risk_contributions():
    S = random_cov(20, 9)
    w = O.risk_parity(S)
    assert w.sum() == pytest.approx(1) and (w > 0).all()
    assert np.allclose(O.risk_contributions(w, S), 1 / 20, atol=1e-8)


def test_risk_parity_special_cases_and_budgets():
    s = np.array([0.04, 0.09, 0.16])
    w = O.risk_parity(np.diag(s))                              # uncorrelated: w ~ 1/sigma
    assert np.allclose(w, (1 / np.sqrt(s)) / (1 / np.sqrt(s)).sum(), atol=1e-8)
    b = np.array([0.5, 0.3, 0.2])
    S = random_cov(3, 2)
    assert np.allclose(O.risk_contributions(O.risk_parity(S, b), S), b, atol=1e-8)
    assert np.allclose(O.risk_parity(np.full((4, 4), 0.02) + 0.03 * np.eye(4)), 0.25)


def test_black_litterman_limits_and_equivalent_form():
    S = random_cov(6, 1); wm = np.full(6, 1 / 6); delta, tau = 2.5, 0.05
    P = np.zeros((2, 6)); P[0, 0], P[0, 1] = 1, -1; P[1, 2] = 1
    q = np.array([0.02, 0.12])
    pi = O.implied_returns(S, wm, delta)
    assert np.allclose(O.black_litterman(S, wm, P, q, delta=delta, tau=tau, confidence=1e-9), pi, atol=1e-6)
    # an (almost) certain absolute view on asset 2 pins its return to q
    mu = O.black_litterman(S, wm, P, q, delta=delta, tau=tau, confidence=1e9)
    assert mu[2] == pytest.approx(0.12, abs=1e-4) and mu[0] - mu[1] == pytest.approx(0.02, abs=1e-4)
    # algebraically equal form: pi + tauSP'(P tauS P' + Omega)^-1 (q - P pi)
    omega = np.diag(np.diag(P @ (tau * S) @ P.T))
    alt = pi + tau * S @ P.T @ np.linalg.solve(P @ (tau * S) @ P.T + omega, q - P @ pi)
    assert np.allclose(O.black_litterman(S, wm, P, q, delta=delta, tau=tau), alt, atol=1e-10)


def test_reverse_optimisation_recovers_market_weights():
    S = random_cov(7, 5); wm = np.random.default_rng(0).dirichlet(np.ones(7))
    pi = O.implied_returns(S, wm, 2.5)
    w = np.linalg.solve(S, pi) / 2.5                           # unconstrained optimum of mu'w - delta/2 w'Sw
    assert np.allclose(w, wm)


def test_clean_removes_dust_clips_and_renormalises():
    w = O._clean(np.array([-1e-9, 0.7, 0.3 + 1e-9, 1e-10]), 1.0)
    assert (w >= 0).all() and w.sum() == pytest.approx(1.0, abs=1e-15) and w[0] == 0 and w[3] == 0


def test_unconstrained_min_variance_closed_form_and_optimality():
    S = random_cov(9, 11)
    w = O.min_variance_unconstrained(S)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    g = S @ w
    assert np.allclose(g, g[0])                                # equal marginal risk everywhere: S w = lambda 1
    assert w @ S @ w == pytest.approx(1 / (np.ones(9) @ np.linalg.solve(S, np.ones(9))))
    wl = O.min_variance(S)
    assert w @ S @ w <= wl @ S @ wl + 1e-12                    # shorts can only help
