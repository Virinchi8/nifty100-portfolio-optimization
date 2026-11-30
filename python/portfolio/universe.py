"""A point-in-time 'Nifty-100-like' universe built from traded value alone.

The real Nifty 100 is chosen by free-float market capitalisation, which NSE's daily price files do
not contain, and its historical constituent lists are not reproduced here.  As a stated substitute
we rank stocks by trailing average rupee turnover and take the top ``size``, reconstituting twice a
year (decided at the last trading day of June and December, effective the next trading day).
Liquidity and size are correlated but not the same: this is a *proxy*, not the index."""
from __future__ import annotations

import numpy as np


def semiannual_rebalance_days(dates: np.ndarray) -> np.ndarray:
    """Indices of the last trading day of June and December (needs the next row to exist)."""
    ym = dates.astype("datetime64[M]")
    month = ym.astype(int) % 12 + 1
    change = np.r_[ym[1:] != ym[:-1], False]
    return np.flatnonzero(change & np.isin(month, (6, 12)))


def liquidity_membership(turnover: np.ndarray, close: np.ndarray, dates: np.ndarray, *,
                         size: int = 100, lookback: int = 126, min_coverage: float = 0.9) -> np.ndarray:
    """(T, N) bool: member on day i iff it was in the top ``size`` by trailing mean turnover at the
    last reconstitution r < i.  Uses rows <= r only, so truncating the future never changes the past."""
    T, N = turnover.shape
    member = np.zeros((T, N), bool)
    rbs = [r for r in semiannual_rebalance_days(dates) if r >= lookback - 1]
    for k, r in enumerate(rbs):
        w = slice(r - lookback + 1, r + 1)
        tv = np.where(np.isfinite(turnover[w]), turnover[w], 0.0)
        traded = np.isfinite(close[w]).mean(axis=0)
        score = tv.mean(axis=0)
        ok = (traded >= min_coverage) & np.isfinite(close[r])
        score = np.where(ok, score, -np.inf)
        top = np.argsort(-score, kind="stable")[:size]
        top = top[np.isfinite(score[top])]
        end = rbs[k + 1] if k + 1 < len(rbs) else T - 1
        member[r + 1: end + 1, top] = True
    return member
