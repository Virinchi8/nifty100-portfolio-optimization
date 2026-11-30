#!/usr/bin/env python3
"""Backtests of every strategy on simulated worlds with known truth (null and planted-alpha), through
the same Indian-cost engine as project 4.  Parameters are fixed a priori (no tuning), so there is no
selection bias; the spread across seeds is the honest uncertainty."""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester import engine, metrics as M  # noqa: E402
from portfolio import strategies as ST  # noqa: E402
from portfolio.truth import make_truth_world  # noqa: E402

RF = 0.06
WARM = 300
STRATS = {
    "Equal weight (1/N)": ST.equal_weight(),
    "Liquidity weight (cap proxy)": ST.liquidity_weight(),
    "Min variance, sample cov": ST.gmv(252, "sample"),
    "Min variance, Ledoit-Wolf": ST.gmv(252, "lw"),
    "Max Sharpe, Ledoit-Wolf": ST.max_sharpe(252, "lw", RF),
    "Risk parity": ST.risk_parity(252, "lw"),
    "Black-Litterman (momentum view)": ST.black_litterman_momentum(252, "lw"),
    "K-Means + GA (max Sharpe)": ST.kmeans_ga(252, objective="sharpe", rf=RF),
    "K-Means + GA (min variance)": ST.kmeans_ga(252, objective="minvar", rf=RF),
}


def stats(res, bench, first=WARM):
    eq = res.equity[first:]
    r = eq[1:] / eq[:-1] - 1
    cost = float(sum(v[first:].sum() for v in res.fees.values()) + res.slippage[first:].sum())
    s = M.summary(eq, res.traded[first:], cost, RF, bench[first:first + len(r)] if bench is not None else None)
    s["sharpe_lo"], s["sharpe_hi"], _ = M.block_bootstrap_sharpe(r, RF, seed=1)
    return {k: (None if not np.isfinite(v) else float(v)) for k, v in s.items()}


def one(args):
    seed, alpha_sd, days = args
    warnings.filterwarnings("ignore")
    m, truth = make_truth_world(seed, n=100, days=days, alpha_sd=alpha_sd)
    out = {"seed": seed, "alpha_sd": alpha_sd, "strategies": {}, "time": {}}
    runs = {}
    for name, f in STRATS.items():
        t0 = time.time()
        runs[name] = engine.run(m, f, cash_rate=RF)
        out["time"][name] = time.time() - t0
    bench = runs["Equal weight (1/N)"].returns
    for name, res in runs.items():
        s = stats(res, None if name.startswith("Equal weight") else bench)
        eq = res.equity[WARM:]
        s["curve"] = [float(x) for x in (eq / eq[0])[::10]]
        out["strategies"][name] = s
    out["dates"] = [str(d) for d in m.dates[WARM::10]]
    return out


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 2800
    res = {"seeds": seeds, "days": days, "rf": RF, "worlds": {}}
    for label, a in (("null", 0.0), ("alpha", 0.05)):
        t0 = time.time()
        with ProcessPoolExecutor() as ex:
            runs = list(ex.map(one, [(s, a, days) for s in range(seeds)]))
        res["worlds"][label] = runs
        print(f"{label}: {time.time() - t0:.0f}s", flush=True)
    Path("../web/data").mkdir(parents=True, exist_ok=True)
    Path("../web/data/backtest.json").write_text(json.dumps(res))
    for label, runs in res["worlds"].items():
        print(f"\n== {label}: mean over {len(runs)} markets (Sharpe is net of costs; ± = std across markets)")
        print(f"{'':34s}{'Sharpe':>8s}{'±':>6s}{'vol':>7s}{'maxDD':>8s}{'turn/yr':>9s}{'cost/yr':>9s}{'beats 1/N':>11s}")
        ew = [r["strategies"]["Equal weight (1/N)"]["sharpe"] for r in runs]
        for name in STRATS:
            sh = [r["strategies"][name]["sharpe"] for r in runs]
            g = lambda k: np.mean([r["strategies"][name][k] for r in runs])    # noqa: E731
            wins = sum(a > b for a, b in zip(sh, ew))
            print(f"{name:34s}{np.mean(sh):8.2f}{np.std(sh):6.2f}{g('vol'):7.2f}{g('max_dd'):8.1%}{g('turnover_pa'):9.1f}{g('cost_drag_pa'):9.2%}{wins:>8d}/{len(runs)}")


if __name__ == "__main__":
    main()
