from datetime import date, timedelta

import numpy as np

from backtester.bhavcopy import Row
from portfolio.data import build_universe


def fake_days(n_days=700, n_sym=40, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.lognormal(18, 1.0, n_sym)                   # persistent liquidity ranking
    px = np.full(n_sym, 100.0)
    out, d = {}, date(2019, 1, 1)
    while len(out) < n_days:
        if d.weekday() < 5:
            rows = {}
            for j in range(n_sym):
                c = px[j] * (1 + rng.normal(0, 0.01)); rows[f"S{j:02d}"] = Row(f"S{j:02d}", px[j], c, px[j], base[j] * rng.lognormal(0, 0.2))
                px[j] = c
            out[d] = rows
        d += timedelta(days=1)
    return out, base


def test_universe_has_requested_size_and_picks_the_most_liquid_names():
    days, base = fake_days()
    m, adjs, rep = build_universe(days, size=10, lookback=60)
    assert rep["members_per_day_median"] == 10
    top10 = {f"S{j:02d}" for j in np.argsort(-base)[:10]}
    last = {m.symbols[j] for j in np.flatnonzero(m.member[-1])}
    assert len(last & top10) >= 9                           # noise in daily turnover can swap a boundary name
    assert set(m.symbols) <= {f"S{j:02d}" for j in range(40)} and len(m.symbols) < 40


def test_members_always_have_prices_and_no_lookahead_in_membership():
    days, _ = fake_days(seed=1)
    m, _, _ = build_universe(days, size=10, lookback=60)
    assert (m.member & ~m.listed).sum() == 0
    keys = sorted(days)[:500]
    m2, _, _ = build_universe({k: days[k] for k in keys}, size=10, lookback=60)
    common = [s for s in m2.symbols if s in m.symbols]
    for s in common:
        a, b = m2.member[:, m2.symbols.index(s)], m.member[:500, m.symbols.index(s)]
        assert np.array_equal(a, b)
