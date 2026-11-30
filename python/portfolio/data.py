"""Build the liquidity-ranked universe from NSE daily files (see universe.py for what 'liquid' means here)."""
from __future__ import annotations

from datetime import date

import numpy as np

from backtester.bhavcopy import Row, build_market
from backtester.market import Market
from .universe import liquidity_membership


def build_universe(days: dict[date, dict[str, Row]], *, size: int = 100, lookback: int = 126,
                   min_adj: float = 0.02) -> tuple[Market, list, dict]:
    """Two passes so memory stays small: (1) rank every symbol by trailing turnover to find the names that are
    ever in the top ``size``; (2) build split-adjusted prices for those names only and attach membership."""
    ds = sorted(days)
    syms = sorted({s for d in days.values() for s in d})
    col = {s: j for j, s in enumerate(syms)}
    T, N = len(ds), len(syms)
    tv = np.zeros((T, N), np.float32); cl = np.full((T, N), np.nan, np.float32)
    for i, d in enumerate(ds):
        for s, r in days[d].items():
            tv[i, col[s]] = r.value; cl[i, col[s]] = r.close
    dates = np.array([np.datetime64(d.isoformat()) for d in ds], dtype="datetime64[D]")
    mem_all = liquidity_membership(tv.astype(float), cl.astype(float), dates, size=size, lookback=lookback)
    cand = [s for s, j in col.items() if mem_all[:, j].any()]
    mk, adjs, _ = build_market(days, min_adj=min_adj, custom=cand)
    member = liquidity_membership(mk.turnover, mk.close, mk.dates, size=size, lookback=lookback)
    # note: ranks are computed on *unadjusted* turnover but adjusted close; coverage only uses finiteness
    mk.member = member
    mk.listed = np.isfinite(mk.close) & np.isfinite(mk.open)
    mk.meta.update({"universe": f"liquidity-top-{size}", "lookback": lookback})
    report = {"symbols_ever_ranked": len(cand), "symbols_in_file": N, "days": T,
              "first_member_day": str(dates[member.any(1)][0]) if member.any() else None,
              "members_per_day_median": int(np.median(member.sum(1)[member.any(1)])) if member.any() else 0}
    return mk, adjs, report
