"""Hand-rolled mutation testing for the portfolio package: break the code in a plausible way and
require the suite to notice.   python scripts/mutation_check.py   (non-zero exit if any mutant survives)

The vendored ``backtester`` package is mutation-tested in its own repository."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "portfolio"

MUTANTS = [
    ("covariance.py", "return X.T @ X / (X.shape[0] - 1)", "return X.T @ X / X.shape[0]", "sample covariance divides by T, not T-1"),
    ("covariance.py", "S = X.T @ X / T\n    m = np.trace(S) / N", "S = X.T @ X / (T - 1)\n    m = np.trace(S) / N", "Ledoit-Wolf uses the wrong scale"),
    ("covariance.py", "delta = b2 / d2\n    return delta", "delta = b2 / (d2 + b2)\n    return delta", "wrong shrinkage intensity"),
    ("covariance.py", "return delta * m * np.eye(N) + (1 - delta) * S, float(delta)", "return delta * np.eye(N) + (1 - delta) * S, float(delta)", "shrinkage target is I, not m*I"),
    ("covariance.py", "b2bar = (np.sum(sq ** 2) - T * np.sum(S * S)) / (T ** 2 * N)", "b2bar = (np.sum(sq ** 2) - T * np.sum(S * S)) / (T * N)", "estimation-error term mis-scaled"),
    ("optimizers.py", "[(0.0, cap)] * n", "[(-1.0, cap)] * n", "shorts allowed"),
    ("optimizers.py", "    m = mu - rf\n    if not np.any", "    m = mu\n    if not np.any", "max Sharpe ignores the risk-free rate"),
    ("optimizers.py", "g = S @ y - b / y\n        if np.linalg.norm", "g = S @ y - b\n        if np.linalg.norm", "risk parity gradient without the log-barrier term"),
    ("optimizers.py", "A = np.linalg.inv(tS)", "A = np.linalg.inv(S)", "Black-Litterman prior precision without tau"),
    ("optimizers.py", "return delta * S @ w_mkt", "return S @ w_mkt", "reverse optimisation forgets risk aversion"),
    ("optimizers.py", "    return w / w.sum()\n\n\ndef max_sharpe", "    return w\n\n\ndef max_sharpe", "weights not renormalised"),
    ("optimizers.py", "return m / m.sum()", "return m", "risk contributions not normalised"),
    ("optimizers.py", "return x / x.sum()", "return x", "closed-form GMV not normalised"),
    ("universe.py", "member[r + 1: end + 1, top] = True", "member[r: end + 1, top] = True", "membership effective on the decision day"),
    ("universe.py", "w = slice(r - lookback + 1, r + 1)", "w = slice(r - lookback + 1, r + 2)", "ranking peeks one day ahead"),
    ("universe.py", "ok = (traded >= min_coverage) & np.isfinite(close[r])", "ok = np.isfinite(close[r])", "coverage filter dropped"),
    ("universe.py", "top = np.argsort(-score, kind=\"stable\")[:size]", "top = np.argsort(score, kind=\"stable\")[:size]", "keeps the LEAST liquid names"),
    ("selection.py", "lab = D.argmin(1)\n            newC", "lab = D.argmax(1)\n            newC", "k-means assigns to the farthest centre"),
    ("selection.py", "s[i] = (b - a) / max(a, b)", "s[i] = (b - a) / a", "silhouette denominator"),
    ("selection.py", "idx[np.argsort(-score[idx], kind=\"stable\")][:per_cluster]", "idx[np.argsort(score[idx], kind=\"stable\")][:per_cluster]", "picks the WORST stock per cluster"),
    ("ga.py", "E = W[order[:elite]]", "E = W[order[-elite:]]", "elitism keeps the worst"),
    ("ga.py", "win = cand[np.arange(m), f[cand].argmax(1)]", "win = cand[np.arange(m), f[cand].argmin(1)]", "tournament selects losers"),
    ("strategies.py", "ok = v.investable & np.isfinite(px).all(axis=0)", "ok = np.isfinite(px).all(axis=0)", "non-members enter the optimiser"),
    ("strategies.py", "rng = np.random.default_rng(seed * 100003 + v.t)", "rng = np.random.default_rng(seed * 100003)", "same random stream every day"),
    ("strategies.py", "P[0, order[:k]] -= 1.0 / k", "P[0, order[:k]] += 1.0 / k", "BL view is long both quintiles"),
    ("strategies.py", "mu = R.mean(axis=0) * ANN\n        return _out(v.close.shape[1], idx, O.max_sharpe(mu, _cov(R, cov) * ANN, rf, cap))", "mu = R.mean(axis=0)\n        return _out(v.close.shape[1], idx, O.max_sharpe(mu, _cov(R, cov) * ANN, rf, cap))", "daily mean against annual covariance"),
    ("strategies.py", "tv = np.nan_to_num(v.turnover[-window:, :][:, idx]).mean(axis=0)", "tv = np.nan_to_num(v.turnover[:window, :][:, idx]).mean(axis=0)", "liquidity weights from the FIRST days"),
]


def main() -> int:
    survivors = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for fname, old, new, why in MUTANTS:
        path = P / fname
        src = path.read_text()
        if old not in src:
            print(f"?? pattern not found in {fname}: {old[:50]!r}")
            survivors.append(why + " (pattern missing)")
            continue
        shutil.rmtree(P / "__pycache__", ignore_errors=True)
        path.write_text(src.replace(old, new, 1))
        try:
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
                                str(ROOT / "tests")], capture_output=True, text=True, env=env, cwd=ROOT)
        finally:
            path.write_text(src)
        caught = r.returncode != 0
        print(("caught   " if caught else "SURVIVED ") + f"{fname:16s} {why}", flush=True)
        if not caught:
            survivors.append(why)
    shutil.rmtree(P / "__pycache__", ignore_errors=True)
    print(f"\n{len(MUTANTS) - len(survivors)}/{len(MUTANTS)} mutants caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
