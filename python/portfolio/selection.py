"""K-Means clustering and cluster-based stock selection (written out so every line can be derived)."""
from __future__ import annotations

import numpy as np


def zscore(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _kmeanspp(X, k, rng):
    """k-means++ seeding: next centre drawn with probability proportional to squared distance to the
    nearest chosen centre."""
    n = len(X)
    c = [X[rng.integers(n)]]
    d2 = np.sum((X - c[0]) ** 2, axis=1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        c.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, np.sum((X - c[-1]) ** 2, axis=1))
    return np.array(c)


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 10, iters: int = 100):
    """Lloyd's algorithm, best of ``n_init`` seedings by inertia.  Returns (labels, centres, inertia)."""
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        for _ in range(iters):
            D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = D.argmin(1)
            newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = D.argmin(1)
        inertia = float(D[np.arange(len(X)), lab].sum())
        if best is None or inertia < best[2]:
            best = (lab, C, inertia)
    return best


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette s_i = (b_i - a_i) / max(a_i, b_i); a = mean distance within own cluster,
    b = smallest mean distance to another cluster.  Singleton clusters score 0."""
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    ks = np.unique(labels)
    if len(ks) < 2:
        return 0.0
    s = np.zeros(n)
    for i in range(n):
        own = labels == labels[i]
        if own.sum() <= 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == j].mean() for j in ks if j != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def best_k(X: np.ndarray, ks, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """k in ``ks`` with the highest mean silhouette."""
    best = None
    for k in ks:
        lab, _, _ = kmeans(X, k, rng, n_init=5)
        sc = silhouette(X, lab)
        if best is None or sc > best[0]:
            best = (sc, k, lab)
    return best[1], best[2]


def pick_per_cluster(labels: np.ndarray, score: np.ndarray, per_cluster: int = 1) -> np.ndarray:
    """Indices of the ``per_cluster`` highest-scoring members of every cluster."""
    out = []
    for j in np.unique(labels):
        idx = np.flatnonzero(labels == j)
        out.extend(idx[np.argsort(-score[idx], kind="stable")][:per_cluster])
    return np.array(sorted(out))
