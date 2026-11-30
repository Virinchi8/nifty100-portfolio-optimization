import numpy as np
import pytest

from portfolio import covariance as C


def test_sample_cov_matches_numpy():
    R = np.random.default_rng(0).normal(size=(80, 6))
    assert np.allclose(C.sample_cov(R), np.cov(R.T))


def test_ledoit_wolf_matches_scikit_learn():
    skl = pytest.importorskip("sklearn.covariance")
    R = np.random.default_rng(1).normal(size=(120, 40)) @ np.random.default_rng(2).normal(size=(40, 40))
    S, d = C.ledoit_wolf(R)
    S2, d2 = skl.ledoit_wolf(R)
    assert d == pytest.approx(d2, abs=1e-10) and np.allclose(S, S2, atol=1e-10)


def test_delta_in_unit_interval_and_shrinks_with_more_data():
    rng = np.random.default_rng(3)
    B = rng.normal(size=(30, 30))
    d_small = C.ledoit_wolf(rng.normal(size=(40, 30)) @ B)[1]
    d_big = C.ledoit_wolf(rng.normal(size=(4000, 30)) @ B)[1]
    assert 0 <= d_big < d_small <= 1


def test_shrinkage_improves_conditioning_and_matches_total_variance():
    R = np.random.default_rng(4).normal(size=(60, 50))
    S = C.sample_cov(R); L, _ = C.ledoit_wolf(R)
    assert C.condition_number(L) < C.condition_number(S) / 3
    # shrinkage toward m*I preserves the trace (total variance) of S_mle
    X = R - R.mean(0)
    assert np.trace(L) == pytest.approx(np.trace(X.T @ X / len(R)))


def test_shrinkage_beats_sample_in_frobenius_error_when_N_close_to_T():
    N, T, wins = 40, 60, 0
    rng = np.random.default_rng(5)
    B = rng.normal(size=(N, N)) / np.sqrt(N)
    true = B @ B.T + 0.2 * np.eye(N)
    Lc = np.linalg.cholesky(true)
    for s in range(20):
        R = np.random.default_rng(100 + s).normal(size=(T, N)) @ Lc.T
        e_s = np.linalg.norm(C.sample_cov(R) - true); e_l = np.linalg.norm(C.ledoit_wolf(R)[0] - true)
        wins += e_l < e_s
    assert wins >= 18


def test_identity_world_shrinks_fully():
    R = np.random.default_rng(6).normal(size=(500, 20))
    S, d = C.ledoit_wolf(R)
    assert d > 0.5 and np.allclose(S, np.eye(20), atol=0.12)
