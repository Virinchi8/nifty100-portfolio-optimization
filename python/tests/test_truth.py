import numpy as np
import pytest

from portfolio.truth import make_truth_world


def test_deterministic_and_shapes():
    a, ta = make_truth_world(1, n=20, days=300); b, tb = make_truth_world(1, n=20, days=300)
    assert np.array_equal(a.close, b.close) and a.close.shape == (300, 20) and ta.cov.shape == (20, 20)
    assert np.all(np.linalg.eigvalsh(ta.cov) > 0)


def test_sample_moments_converge_to_the_stated_truth():
    m, t = make_truth_world(2, n=15, days=60000)
    r = m.close[1:] / m.close[:-1] - 1
    assert np.abs(r.mean(0) * 252 - t.mu).max() < 0.05
    assert np.abs(np.cov(r.T) * 252 - t.cov).max() < 0.02
    assert np.abs(np.cov(r.T) * 252 / t.cov - 1).mean() < 0.05


def test_capm_null_world_has_no_alpha_and_planted_world_does():
    _, t0 = make_truth_world(3, n=50, days=10); _, t1 = make_truth_world(3, n=50, days=10, alpha_sd=0.05)
    assert np.all(t0.alpha == 0) and np.allclose(t0.mu, t0.rf + t0.beta * 0.06)
    assert t1.alpha.std() == pytest.approx(0.05, rel=0.35)


def test_open_prices_are_positive_and_near_previous_close():
    m, _ = make_truth_world(4, n=30, days=500)
    assert (m.open > 0).all() and (m.close > 0).all()
    assert np.abs(m.open[1:] / m.close[:-1] - 1).max() < 0.4
