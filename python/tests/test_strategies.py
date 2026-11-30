import numpy as np
import pytest

from backtester import engine
from backtester.engine import View
from portfolio import strategies as ST

T0 = 520
ALL = {
    "ew": ST.equal_weight(), "liq": ST.liquidity_weight(), "gmv_lw": ST.gmv(252, "lw"),
    "gmv_s": ST.gmv(252, "sample"), "ms": ST.max_sharpe(252, "lw"), "erc": ST.risk_parity(252, "lw"),
    "bl": ST.black_litterman_momentum(252, "lw"), "kga": ST.kmeans_ga(252, pop=40, gens=30),
}


@pytest.mark.parametrize("name", list(ALL))
def test_weights_are_long_only_on_investable_names_and_sum_to_one(partial_market, name):
    m = partial_market; v = View(m, T0)
    w = ALL[name](v)
    assert (w >= -1e-12).all() and w.sum() == pytest.approx(1.0, abs=1e-8)
    assert not w[~v.investable].any() and not w[:12].any()


@pytest.mark.parametrize("name", list(ALL))
def test_future_rows_cannot_change_a_decision(small_market, name):
    m = small_market
    w0 = ALL[name](View(m, T0))
    from backtester.market import Market
    rng = np.random.default_rng(0)
    junk = lambda a: np.vstack([a[: T0 + 1], a[T0 + 1:] * rng.uniform(0.2, 5, a[T0 + 1:].shape)])   # noqa: E731
    m2 = Market(m.dates, m.symbols, junk(m.open), junk(m.close), junk(m.turnover), m.member)
    assert np.array_equal(w0, ALL[name](View(m2, T0)))


def test_min_variance_strategy_has_lower_trailing_variance_than_equal_weight(small_market):
    v = View(small_market, T0)
    R, idx = ST.window_returns(v, 252)
    wg = ST.gmv(252, "sample")(v)[idx]; we = np.full(len(idx), 1 / len(idx))
    S = np.cov(R.T)
    assert wg @ S @ wg < we @ S @ we


def test_ga_pipeline_is_reproducible_per_day_and_differs_across_days(small_market):
    f = ST.kmeans_ga(252, pop=40, gens=30)
    a = f(View(small_market, T0)); b = f(View(small_market, T0)); c = f(View(small_market, T0 + 21))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_strategies_run_through_the_engine_with_costs(small_market):
    m = small_market
    res = engine.run(m, ST.risk_parity(252, "lw"), cash_rate=0.06, rebalance_days=np.arange(300, m.T - 1, 21))
    assert np.isfinite(res.equity).all() and res.total_costs > 0 and res.equity[-1] > 0


def test_max_sharpe_strategy_uses_annualised_inputs(partial_market):
    from portfolio import optimizers as O
    v = View(partial_market, T0)
    R, idx = ST.window_returns(v, 252)
    from portfolio import covariance as C
    expect = O.max_sharpe(R.mean(0) * 252, C.ledoit_wolf(R)[0] * 252, 0.06, 1.0)
    got = ST.max_sharpe(252, "lw", 0.06)(v)[idx]
    assert np.allclose(got, expect, atol=1e-6)


def test_liquidity_weights_follow_recent_not_early_turnover(partial_market):
    m = partial_market
    from backtester.market import Market
    tv = m.turnover.copy(); tv[:200, :] = tv[:200, ::-1]       # make the first 200 days a different ranking
    v = View(Market(m.dates, m.symbols, m.open, m.close, tv, m.member), T0)
    idx = np.flatnonzero(v.investable)
    expect = tv[T0 + 1 - 126: T0 + 1][:, idx].mean(0); expect = expect / expect.sum()
    assert np.allclose(ST.liquidity_weight(126)(v)[idx], expect)


def test_random_seed_depends_on_the_decision_day(partial_market, monkeypatch):
    seen = []
    orig = np.random.default_rng
    monkeypatch.setattr(ST.np.random, "default_rng", lambda s=None: (seen.append(s), orig(s))[1])
    f = ST.kmeans_ga(252, pop=20, gens=5)
    f(View(partial_market, T0)); f(View(partial_market, T0)); f(View(partial_market, T0 + 21))
    assert seen[0] == seen[1] and seen[0] != seen[2]


def test_black_litterman_view_is_long_top_short_bottom_momentum(partial_market, monkeypatch):
    captured = {}
    orig = ST.O.black_litterman

    def spy(S, w_mkt, P, q, **kw):
        captured["P"], captured["R"] = P.copy(), None
        return orig(S, w_mkt, P, q, **kw)
    monkeypatch.setattr(ST.O, "black_litterman", spy)
    v = View(partial_market, T0)
    ST.black_litterman_momentum(252, "lw", quantile=0.2)(v)
    P = captured["P"][0]
    R, idx = ST.window_returns(v, 252)
    mom = np.prod(1 + R[:-21], axis=0) - 1.0
    assert P.sum() == pytest.approx(0.0, abs=1e-12) and P[mom.argmax()] > 0 and P[mom.argmin()] < 0
    assert (P > 0).sum() == (P < 0).sum() == int(round(0.2 * len(idx)))
