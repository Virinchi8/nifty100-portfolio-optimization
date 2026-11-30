#!/usr/bin/env python3
"""Estimation-error study on a world with KNOWN mean and covariance (no backtest engine).

For each window length T draw T daily returns from the true model, estimate, optimise, and score the
weights against the TRUTH:  variance = w'Sigma w  and  Sharpe = (mu'w - rf) / sqrt(w'Sigma w).  Because
the truth is known, the score has no sampling noise at all."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio import covariance as C, optimizers as O  # noqa: E402
from portfolio.truth import make_truth_world  # noqa: E402

WINDOWS = [60, 120, 252, 504, 1008]
N = 100


def one(args):
    seed, alpha_sd = args
    m, t = make_truth_world(seed, n=N, days=max(WINDOWS) + 5, alpha_sd=alpha_sd)
    r = m.close[1:] / m.close[:-1] - 1
    S_true, mu_true, rf = t.cov, t.mu, t.rf
    var = lambda w: float(w @ S_true @ w)                                        # noqa: E731
    shp = lambda w: float((mu_true @ w - rf) / np.sqrt(w @ S_true @ w))          # noqa: E731
    w_opt_v = O.min_variance(S_true); w_opt_s = O.max_sharpe(mu_true, S_true, rf)
    w_opt_u = O.min_variance_unconstrained(S_true)
    ew = np.full(N, 1 / N)
    out = {"var_opt": var(w_opt_v), "var_opt_unc": var(w_opt_u), "sharpe_opt": shp(w_opt_s), "var_ew": var(ew), "sharpe_ew": shp(ew), "rows": {}}
    for T in WINDOWS:
        R = r[-T:]
        Ss, (Sl, delta) = C.sample_cov(R), C.ledoit_wolf(R)
        mu_hat = R.mean(0) * 252
        row = {"delta": delta, "cond_sample": C.condition_number(Ss), "cond_lw": C.condition_number(Sl)}
        W = {"gmv_sample": O.min_variance(Ss), "gmv_lw": O.min_variance(Sl), "erc_lw": O.risk_parity(Sl),
             "gmv_lw_cap5": O.min_variance(Sl, cap=0.05),
             "gmv_unc_sample": O.min_variance_unconstrained(Ss), "gmv_unc_lw": O.min_variance_unconstrained(Sl)}
        for k, w in W.items():
            row[k] = {"var": var(w), "sharpe": shp(w), "max_w": float(w.max()), "n_held": int((w > 1e-4).sum())}
        # annualised inputs for max-Sharpe
        for k, S_est in (("maxsharpe_sample", Ss), ("maxsharpe_lw", Sl)):
            w = O.max_sharpe(mu_hat, S_est * 252, rf)
            row[k] = {"var": var(w), "sharpe": shp(w), "max_w": float(w.max()), "n_held": int((w > 1e-4).sum())}
        out["rows"][T] = row
    return out


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    res = {}
    for label, a in (("null", 0.0), ("alpha", 0.05)):
        with ProcessPoolExecutor() as ex:
            runs = list(ex.map(one, [(s, a) for s in range(seeds)]))
        agg = {"n_assets": N, "seeds": seeds, "var_opt": float(np.mean([x["var_opt"] for x in runs])),
               "var_opt_unc": float(np.mean([x["var_opt_unc"] for x in runs])),
               "var_ew": float(np.mean([x["var_ew"] for x in runs])),
               "sharpe_opt": float(np.mean([x["sharpe_opt"] for x in runs])),
               "sharpe_ew": float(np.mean([x["sharpe_ew"] for x in runs])), "by_window": {}}
        for T in WINDOWS:
            d = {}
            for k in runs[0]["rows"][T]:
                if isinstance(runs[0]["rows"][T][k], dict):
                    d[k] = {f: float(np.mean([x["rows"][T][k][f] for x in runs])) for f in runs[0]["rows"][T][k]}
                else:
                    d[k] = float(np.mean([x["rows"][T][k] for x in runs]))
            agg["by_window"][T] = d
        res[label] = agg
    Path("../web/data").mkdir(parents=True, exist_ok=True)
    Path("../web/data/estimation.json").write_text(json.dumps(res, indent=1))
    for label in res:
        a = res[label]
        print(f"\n== {label}  (N={N}, {a['seeds']} seeds)   1/N vol {np.sqrt(a['var_ew']):.3f}  long-only optimum {np.sqrt(a['var_opt']):.3f}  unconstrained optimum {np.sqrt(a['var_opt_unc']):.3f}  "
              f"1/N Sharpe {a['sharpe_ew']:.2f}  best possible Sharpe {a['sharpe_opt']:.2f}")
        print(f"{'T':>5} {'delta':>6} | GMV-vol: {'sample':>7}{'LW':>7}{'ERC':>7}{'UNCs':>7}{'UNClw':>7} | Sharpe: {'GMVs':>6}{'GMVlw':>6}{'MSsamp':>7}{'MSlw':>6}")
        for T, d in a["by_window"].items():
            print(f"{T:>5} {d['delta']:6.2f} |          {np.sqrt(d['gmv_sample']['var']):7.3f}{np.sqrt(d['gmv_lw']['var']):7.3f}"
                  f"{np.sqrt(d['erc_lw']['var']):7.3f}{np.sqrt(d['gmv_unc_sample']['var']):7.3f}{np.sqrt(d['gmv_unc_lw']['var']):7.3f} |         {d['gmv_sample']['sharpe']:6.2f}{d['gmv_lw']['sharpe']:6.2f}"
                  f"{d['maxsharpe_sample']['sharpe']:7.2f}{d['maxsharpe_lw']['sharpe']:6.2f}")


if __name__ == "__main__":
    main()
