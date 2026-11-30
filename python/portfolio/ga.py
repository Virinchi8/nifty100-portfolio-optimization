"""A real-coded genetic algorithm over the long-only simplex {w >= 0, sum w = 1}.

Included to test, not to endorse: portfolio variance and Sharpe over the simplex are convex or
quasi-convex, so exact solvers (optimizers.py) find the optimum directly.  A GA only approximates it,
with run-to-run noise.  ``tests`` and the experiments measure that gap."""
from __future__ import annotations

import numpy as np


def _repair(W: np.ndarray, cap: float) -> np.ndarray:
    W = np.clip(W, 0.0, None)
    W = W / W.sum(axis=1, keepdims=True)
    if cap < 1.0:
        for _ in range(20):                      # clip then redistribute the excess to uncapped names
            over = W > cap
            if not over.any():
                break
            excess = (W - cap).clip(0).sum(axis=1, keepdims=True)
            W = np.minimum(W, cap)
            room = (W < cap) * 1.0
            W = W + excess * room / np.maximum(room.sum(axis=1, keepdims=True), 1)
        W = W / W.sum(axis=1, keepdims=True)
    return W


def genetic_optimize(fitness, n: int, rng: np.random.Generator, *, pop: int = 100, gens: int = 200,
                     elite: int = 2, tournament: int = 3, mut_prob: float = 0.3, mut_sigma: float = 0.02,
                     cap: float = 1.0, seed_weights: np.ndarray | None = None):
    """Maximise ``fitness(W)`` (W is (P, n), returns (P,)).  Returns (best weights, best fitness history).

    Operators: tournament selection; blend crossover child = a p1 + (1-a) p2, a ~ U(0,1) (stays on the
    simplex because it is a convex combination); Gaussian mutation on a random subset followed by
    clipping at 0 and renormalising; ``elite`` best kept unchanged each generation."""
    W = rng.dirichlet(np.ones(n), size=pop)
    W[0] = 1.0 / n
    if seed_weights is not None:
        W[1] = seed_weights
    W = _repair(W, cap)
    hist = []
    for _ in range(gens):
        f = fitness(W)
        order = np.argsort(-f)
        hist.append(float(f[order[0]]))
        E = W[order[:elite]]
        # tournament selection of 2*(pop-elite) parents
        m = 2 * (pop - elite)
        cand = rng.integers(0, pop, size=(m, tournament))
        win = cand[np.arange(m), f[cand].argmax(1)]
        P1, P2 = W[win[: m // 2]], W[win[m // 2:]]
        a = rng.random((m // 2, 1))
        C = a * P1 + (1 - a) * P2
        mask = rng.random(C.shape) < mut_prob * 0.5
        C = C + mask * rng.normal(0.0, mut_sigma, C.shape)
        W = np.vstack([E, _repair(C, cap)])
    f = fitness(W)
    i = int(np.argmax(f))
    hist.append(float(f[i]))
    return W[i], np.array(hist)
