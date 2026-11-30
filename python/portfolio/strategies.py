"""Portfolio strategies for the engine: ``f(view) -> target weights`` using only rows 0..t.

Every strategy uses the last ``window`` daily returns of stocks that are members today and traded on
every day of the window.  Randomised ones (K-Means, GA) seed from the decision day, so a run is
reproducible and a re-run of the same day gives the same answer."""
from __future__ import annotations

import numpy as np

from backtester.engine import View
from . import covariance as C, optimizers as O, selection as S
from .ga import genetic_optimize

ANN = 252


def window_returns(v: View, window: int, min_names: int = 10):
    """(R, idx): simple daily returns over the window for investable stocks with no gaps, else (None, None)."""
    if v.t < window:
        return None, None
    px = v.close[-(window + 1):]
    ok = v.investable & np.isfinite(px).all(axis=0)
    idx = np.flatnonzero(ok)
    if len(idx) < min_names:
        return None, None
    p = px[:, idx]
    return p[1:] / p[:-1] - 1.0, idx


def _out(n_total, idx, w):
    out = np.zeros(n_total)
    out[idx] = w
    return out


def _cov(R, kind):
    return C.ledoit_wolf(R)[0] if kind == "lw" else C.sample_cov(R)


def _liq_weights(v: View, idx, window=126):
    tv = np.nan_to_num(v.turnover[-window:, :][:, idx]).mean(axis=0)
    return tv / tv.sum()


def equal_weight():
    def f(v):
        w = v.investable.astype(float)
        return w / w.sum() if w.sum() else w
    f.params = dict(name="equal_weight")
    return f


def liquidity_weight(window: int = 126):
    """'Market-cap-weighted' stand-in: weight proportional to trailing average traded value."""
    def f(v):
        idx = np.flatnonzero(v.investable)
        if len(idx) == 0:
            return np.zeros(v.close.shape[1])
        return _out(v.close.shape[1], idx, _liq_weights(v, idx, min(window, v.t + 1)))
    f.params = dict(name="liquidity_weight", window=window)
    return f


def gmv(window: int = 252, cov: str = "lw", cap: float = 1.0):
    def f(v):
        R, idx = window_returns(v, window)
        if R is None:
            return np.zeros(v.close.shape[1])
        return _out(v.close.shape[1], idx, O.min_variance(_cov(R, cov), cap))
    f.params = dict(name="gmv", window=window, cov=cov, cap=cap)
    return f


def max_sharpe(window: int = 252, cov: str = "lw", rf: float = 0.06, cap: float = 1.0):
    def f(v):
        R, idx = window_returns(v, window)
        if R is None:
            return np.zeros(v.close.shape[1])
        mu = R.mean(axis=0) * ANN
        return _out(v.close.shape[1], idx, O.max_sharpe(mu, _cov(R, cov) * ANN, rf, cap))
    f.params = dict(name="max_sharpe", window=window, cov=cov, rf=rf, cap=cap)
    return f


def risk_parity(window: int = 252, cov: str = "lw"):
    def f(v):
        R, idx = window_returns(v, window)
        if R is None:
            return np.zeros(v.close.shape[1])
        return _out(v.close.shape[1], idx, O.risk_parity(_cov(R, cov)))
    f.params = dict(name="risk_parity", window=window, cov=cov)
    return f


def black_litterman_momentum(window: int = 252, cov: str = "lw", delta: float = 2.5, tau: float = 0.05,
                             view_return: float = 0.03, confidence: float = 1.0, quantile: float = 0.2,
                             cap: float = 1.0):
    """BL with one systematic view: the top-momentum quintile beats the bottom quintile by ``view_return``
    a year (momentum = return from t-window to t-21).  Market weights = liquidity weights (proxy)."""
    def f(v):
        R, idx = window_returns(v, window)
        if R is None:
            return np.zeros(v.close.shape[1])
        n = len(idx)
        S_ = _cov(R, cov) * ANN
        mom = np.prod(1 + R[:-21], axis=0) - 1.0
        k = max(1, int(round(quantile * n)))
        order = np.argsort(mom)
        P = np.zeros((1, n)); P[0, order[-k:]] = 1.0 / k; P[0, order[:k]] -= 1.0 / k
        wm = _liq_weights(v, idx, min(126, v.t + 1))
        mu = O.black_litterman(S_, wm, P, np.array([view_return]), delta=delta, tau=tau, confidence=confidence)
        return _out(v.close.shape[1], idx, O.mean_variance(mu, S_, delta, cap))
    f.params = dict(name="black_litterman", window=window, cov=cov, delta=delta, tau=tau,
                    view_return=view_return, confidence=confidence)
    return f


def kmeans_ga(window: int = 252, k: int | None = None, k_range=(3, 4, 5, 6, 8, 10), per_cluster: int = 2,
              objective: str = "sharpe", rf: float = 0.06, cov: str = "sample", pop: int = 100,
              gens: int = 150, cap: float = 1.0, seed: int = 0):
    """The pipeline of the paper: K-Means picks a diversified subset, a GA weights it.

    Features per stock: annualised mean return and volatility (z-scored).  k by silhouette over ``k_range``
    unless fixed.  From each cluster the ``per_cluster`` stocks with the best trailing Sharpe are kept
    (the paper's exact rule is unknown to us; this is a stated choice).  The GA maximises Sharpe or
    minimises variance on the chosen stocks."""
    def f(v):
        R, idx = window_returns(v, window)
        if R is None:
            return np.zeros(v.close.shape[1])
        rng = np.random.default_rng(seed * 100003 + v.t)
        mu = R.mean(axis=0) * ANN
        sd = R.std(axis=0, ddof=1) * np.sqrt(ANN)
        X = S.zscore(np.c_[mu, sd])
        if k is None:
            kk, lab = S.best_k(X, [x for x in k_range if x < len(idx)], rng)
        else:
            lab = S.kmeans(X, k, rng)[0]
        sel = S.pick_per_cluster(lab, (mu - rf) / sd, per_cluster)
        Rs = R[:, sel]
        Sg = _cov(Rs, cov) * ANN
        ms = mu[sel]
        if objective == "sharpe":
            def fit(W):
                return (W @ (ms - rf)) / np.sqrt(np.einsum("pi,ij,pj->p", W, Sg, W))
        else:
            def fit(W):
                return -np.einsum("pi,ij,pj->p", W, Sg, W)
        w, _ = genetic_optimize(fit, len(sel), rng, pop=pop, gens=gens, cap=cap)
        return _out(v.close.shape[1], idx[sel], w)
    f.params = dict(name="kmeans_ga", window=window, k=k, per_cluster=per_cluster, objective=objective, cov=cov)
    return f
