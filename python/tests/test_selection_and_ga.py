import numpy as np
import pytest
from conftest import random_cov

from portfolio import optimizers as O, selection as Sel
from portfolio.ga import genetic_optimize


def blobs(seed=0, per=30):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [8, 0], [0, 8.0]])
    X = np.vstack([c + rng.normal(0, 0.6, (per, 2)) for c in centres])
    return X, np.repeat([0, 1, 2], per)


def purity(lab, true):
    return sum(np.bincount(true[lab == j]).max() for j in np.unique(lab)) / len(true)


def test_kmeans_recovers_separated_blobs_and_matches_sklearn_inertia():
    X, y = blobs()
    lab, C, inertia = Sel.kmeans(X, 3, np.random.default_rng(0))
    assert purity(lab, y) == 1.0
    skl = pytest.importorskip("sklearn.cluster")
    assert inertia == pytest.approx(skl.KMeans(3, n_init=10, random_state=0).fit(X).inertia_, rel=1e-6)


def test_silhouette_matches_sklearn_and_best_k_finds_three():
    X, y = blobs(1)
    skl = pytest.importorskip("sklearn.metrics")
    assert Sel.silhouette(X, y) == pytest.approx(skl.silhouette_score(X, y), abs=1e-10)
    k, lab = Sel.best_k(X, [2, 3, 4, 5, 6], np.random.default_rng(1))
    assert k == 3


def test_pick_per_cluster_takes_best_scores():
    lab = np.array([0, 0, 0, 1, 1, 2]); score = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 0.0])
    assert list(Sel.pick_per_cluster(lab, score, 1)) == [1, 3, 5]
    assert list(Sel.pick_per_cluster(lab, score, 2)) == [1, 2, 3, 4, 5]


def test_ga_stays_on_simplex_respects_cap_and_is_deterministic():
    S = random_cov(10, 0)
    fit = lambda W: -np.einsum("pi,ij,pj->p", W, S, W)             # noqa: E731
    w1, h = genetic_optimize(fit, 10, np.random.default_rng(3), gens=60)
    w2, _ = genetic_optimize(fit, 10, np.random.default_rng(3), gens=60)
    assert np.array_equal(w1, w2) and w1.sum() == pytest.approx(1) and (w1 >= 0).all()
    assert (np.diff(h) >= -1e-15).all()                            # elitism: best never gets worse
    wc, _ = genetic_optimize(fit, 10, np.random.default_rng(3), gens=60, cap=0.15)
    assert wc.max() <= 0.15 + 1e-9 and wc.sum() == pytest.approx(1)


def test_ga_approaches_but_never_beats_the_exact_minimum_variance():
    S = random_cov(12, 2)
    exact = O.min_variance(S); v_exact = exact @ S @ exact
    fit = lambda W: -np.einsum("pi,ij,pj->p", W, S, W)             # noqa: E731
    w, _ = genetic_optimize(fit, 12, np.random.default_rng(0), pop=200, gens=400)
    v = w @ S @ w
    assert v >= v_exact - 1e-12            # the exact solver is optimal
    assert v <= v_exact * 1.10             # and the GA gets within 10% on a small convex problem
