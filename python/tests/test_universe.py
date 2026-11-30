import numpy as np

from portfolio import universe as U


def _dates(n=900):
    return np.arange(np.datetime64("2019-01-01"), np.datetime64("2019-01-01") + n).astype("datetime64[D]")


def _bus(dates):
    return dates[np.is_busday(dates)]


def test_rebalance_days_are_last_trading_day_of_june_and_december():
    d = _bus(_dates())
    r = U.semiannual_rebalance_days(d)
    assert len(r) >= 4
    for i in r:
        assert str(d[i])[5:7] in ("06", "12") and str(d[i + 1])[5:7] in ("07", "01")


def test_top_by_trailing_turnover_effective_next_day_only():
    d = _bus(_dates()); T, N = len(d), 6
    close = np.full((T, N), 100.0)
    tv = np.tile(np.array([6, 5, 4, 3, 2, 1.0]), (T, 1)) * 1e6
    m = U.liquidity_membership(tv, close, d, size=3, lookback=60)
    r0, r1 = U.semiannual_rebalance_days(d)[:2]
    assert not m[: r0 + 1].any()                       # nothing is decided yet, and the decision day itself is empty
    assert m[r0 + 1, :3].all() and not m[r0 + 1, 3:].any()
    assert m[r1 + 1, :3].all() and not m[r1 + 1, 3:].any()


def test_membership_follows_a_liquidity_change_only_at_the_next_reconstitution():
    d = _bus(_dates()); T, N = len(d), 4
    close = np.full((T, N), 100.0); tv = np.tile(np.array([4, 3, 2, 1.0]), (T, 1)) * 1e6
    r = U.semiannual_rebalance_days(d)
    switch = r[1] - 30
    tv[switch:, 3] = 9e6                               # stock 3 becomes the most liquid 30 days before the reconstitution
    m = U.liquidity_membership(tv, close, d, size=2, lookback=20)
    assert not m[switch + 5, 3]                        # not a member yet: reconstitution has not happened
    assert m[r[1] + 1, 3] and m[r[1] + 1, 0] and not m[r[1] + 1, 1]   # now top-2 = {3, 0}; stock 1 dropped
    assert m[r[1], 1] and not m[r[1], 3]               # on the decision day itself the old list still applies


def test_no_lookahead_truncation_invariance():
    d = _bus(_dates()); T, N = len(d), 20
    rng = np.random.default_rng(0)
    tv = rng.lognormal(15, 1, (T, N)); close = 100 + rng.normal(size=(T, N)).cumsum(0) * 0.1
    full = U.liquidity_membership(tv, close, d, size=5, lookback=60)
    for cut in (300, 450, 600):
        part = U.liquidity_membership(tv[:cut], close[:cut], d[:cut], size=5, lookback=60)
        assert np.array_equal(part, full[:cut])


def test_untraded_names_are_excluded():
    d = _bus(_dates()); T, N = len(d), 3
    close = np.full((T, N), 100.0); tv = np.tile(np.array([9, 5, 1.0]), (T, 1)) * 1e6
    close[:, 0] = np.nan                                              # biggest by turnover but never trades
    m = U.liquidity_membership(tv, close, d, size=2, lookback=60)
    assert not m[:, 0].any() and m[-1, 1] and m[-1, 2]


def test_decision_day_ranking_ignores_the_next_days_data():
    d = _bus(_dates()); T, N = len(d), 5
    close = np.full((T, N), 100.0); tv = np.tile(np.array([5, 4, 3, 2, 1.0]), (T, 1)) * 1e6
    r = U.semiannual_rebalance_days(d)[1]
    base = U.liquidity_membership(tv, close, d, size=2, lookback=20)
    tv2 = tv.copy(); tv2[r + 1, 4] = 1e15                      # a giant print on the first *effective* day
    assert np.array_equal(base, U.liquidity_membership(tv2, close, d, size=2, lookback=20))


def test_names_missing_much_of_the_window_are_excluded_even_if_very_liquid():
    d = _bus(_dates()); T, N = len(d), 3
    tv = np.tile(np.array([9, 5, 1.0]), (T, 1)) * 1e6; close = np.full((T, N), 100.0)
    r = U.semiannual_rebalance_days(d)[1]
    close[r - 50: r - 20, 0] = np.nan                          # 30 of 60 window days missing (50% coverage)
    m = U.liquidity_membership(tv, close, d, size=2, lookback=60)
    assert not m[r + 1, 0] and m[r + 1, 1] and m[r + 1, 2]
