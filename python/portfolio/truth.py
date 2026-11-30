"""A simulated market whose true expected returns and covariance are known.

Why: on real data nobody knows the truth, so "optimiser A beat optimiser B" cannot be separated from
luck.  Here the truth is a three-factor model with constant covariance (deliberately kind to the
optimisers: real covariances move) and CAPM expected returns, so:
  * out-of-sample variance of any weight vector is exactly w'Sigma w, with no sampling noise;
  * the best possible Sharpe ratio is known;
  * ``alpha_sd`` > 0 plants persistent stock-level alphas, so we can also ask what optimisation does when
    there *is* something to find.  ``alpha_sd`` = 0 is the null world.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backtester.market import Market


@dataclass
class Truth:
    mu: np.ndarray          # annual expected simple return per stock
    cov: np.ndarray         # annual covariance
    rf: float
    beta: np.ndarray
    alpha: np.ndarray
    liq: np.ndarray         # base rupee turnover per stock


def make_truth_world(seed: int, n: int = 100, days: int = 3000, *, alpha_sd: float = 0.0, rf: float = 0.06,
                     premium: float = 0.06, mkt_vol: float = 0.18, start: str = "2010-01-04",
                     overnight_share: float = 0.4) -> tuple[Market, Truth]:
    rng = np.random.default_rng(seed)
    beta = np.clip(rng.normal(1.0, 0.3, n), 0.3, 1.8)
    style = rng.normal(0.0, 0.5, (n, 2))
    B = np.c_[beta, style]
    fvol = np.array([mkt_vol, 0.08, 0.08])
    idio = np.clip(rng.lognormal(np.log(0.25), 0.3, n), 0.10, 0.70)
    cov = B @ np.diag(fvol ** 2) @ B.T + np.diag(idio ** 2)
    alpha = rng.normal(0.0, alpha_sd, n) if alpha_sd > 0 else np.zeros(n)
    mu = rf + beta * premium + alpha                       # CAPM + planted alpha; style factors carry no premium

    def t5(size):
        return rng.standard_t(5, size) / np.sqrt(5 / 3)    # unit variance, fat tails

    f = t5((days, 3)) * fvol / np.sqrt(252)
    e = t5((days, n)) * idio / np.sqrt(252)
    r = mu / 252 + f @ B.T + e                              # E[r] = mu/252 exactly; Cov = cov/252 exactly
    close = 100.0 * np.cumprod(1.0 + r, axis=0) * np.exp(rng.normal(0, 0.3, n))
    prev = np.vstack([close[0] / (1.0 + r[0]), close[:-1]])
    gap = overnight_share * r + rng.normal(0, 0.3, (days, n)) * idio / np.sqrt(252) * 0.5
    open_ = prev * (1.0 + gap)
    liq = np.exp(rng.normal(18.0, 0.9, n))
    turnover = liq * np.exp(rng.normal(0, 0.35, (days, n)))
    dates = np.arange(np.datetime64(start), np.datetime64(start) + int(days * 1.45)).astype("datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    mk = Market(dates, [f"S{i:03d}" for i in range(n)], open_, close, turnover, np.ones((days, n), bool),
                meta={"synthetic": True, "universe": "truth-world", "seed": seed, "alpha_sd": alpha_sd})
    return mk, Truth(mu, cov, rf, beta, alpha, liq)
