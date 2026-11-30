import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def random_cov(n, seed=0, ridge=0.05):
    A = np.random.default_rng(seed).normal(size=(n, n))
    return A @ A.T / n + ridge * np.eye(n)


@pytest.fixture(scope="session")
def small_market():
    from backtester.synthetic import make_market
    return make_market(5, n_stocks=40, n_days=900, signal_strength=0.0)


@pytest.fixture(scope="session")
def partial_market(small_market):
    """Same prices, but the first 12 stocks are not members (they must never be held)."""
    from backtester.market import Market
    m = small_market
    mem = m.member.copy(); mem[:, :12] = False
    return Market(m.dates, m.symbols, m.open, m.close, m.turnover, mem)
