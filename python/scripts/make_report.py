#!/usr/bin/env python3
"""Turn web/data/{estimation,backtest}.json into docs/results.md (tables) and docs/fig_*.png, so the
README never quotes a number that is not in the result files.   python scripts/make_report.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EST = json.loads((ROOT / "web/data/estimation.json").read_text())
BT = json.loads((ROOT / "web/data/backtest.json").read_text())
EW = "Equal weight (1/N)"
C = ["#257de0", "#f47230", "#00b894", "#444444"]


def paired(runs):
    names = list(runs[0]["strategies"])
    out = {}
    for n in names:
        sh = np.array([r["strategies"][n]["sharpe"] for r in runs])
        d = sh - np.array([r["strategies"][EW]["sharpe"] for r in runs])
        g = lambda k: float(np.mean([r["strategies"][n][k] for r in runs]))
        out[n] = dict(sharpe=sh.mean(), sd=sh.std(ddof=1), diff=d.mean(), se=0.0 if n == EW else d.std(ddof=1) / np.sqrt(len(d)),
                      wins=int((d > 0).sum()), n=len(d), vol=g("vol"), max_dd=g("max_dd"), turn=g("turnover_pa"), cost=g("cost_drag_pa"))
    return out


def verdict(d, se):
    return "better" if d - 2 * se > 0 else "worse" if d + 2 * se < 0 else "indistinguishable"


def md_backtest(world, label):
    st = paired(BT["worlds"][world])
    L = [f"### {label} ({len(BT['worlds'][world])} simulated markets)", "",
         "| Strategy | Sharpe (sd across markets) | vs 1/N, paired (±2 s.e.) | Beat 1/N | Verdict | Vol | Max DD | Turnover/yr | Cost drag/yr |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, s in st.items():
        if n == EW:
            L.append(f"| {n} | {s['sharpe']:.2f} ({s['sd']:.2f}) | – | – | – | {s['vol']:.1%} | {s['max_dd']:.1%} | {s['turn']:.2f} | {s['cost']:.2%} |")
        else:
            L.append(f"| {n} | {s['sharpe']:.2f} ({s['sd']:.2f}) | {s['diff']:+.2f} ± {2 * s['se']:.2f} | {s['wins']}/{s['n']} | {verdict(s['diff'], s['se'])} | {s['vol']:.1%} | {s['max_dd']:.1%} | {s['turn']:.2f} | {s['cost']:.2%} |")
    return "\n".join(L).replace("-", "−", 0), st


def md_estimation():
    L = []
    for k, label in (("null", "Null world"), ("alpha", "Planted-alpha world")):
        e = EST[k]
        L += [f"### {label} ({e['seeds']} markets, {e['n_assets']} stocks)", "",
              f"Best possible Sharpe {e['sharpe_opt']:.2f}; equal weight {e['sharpe_ew']:.2f}; minimum true volatility long-only {np.sqrt(e['var_opt']):.1%}, unconstrained {np.sqrt(e['var_opt_unc']):.1%}.", "",
              "| T (days) | LW δ | vol long-only sample | vol long-only LW | vol risk parity | vol unconstrained sample | vol unconstrained LW | true Sharpe max-Sharpe (sample) | true Sharpe max-Sharpe (LW) |", "|---|---|---|---|---|---|---|---|---|"]
        for T in sorted(e["by_window"], key=int):
            w = e["by_window"][T]
            L.append(f"| {T} | {w['delta']:.2f} | {np.sqrt(w['gmv_sample']['var']):.1%} | {np.sqrt(w['gmv_lw']['var']):.1%} | {np.sqrt(w['erc_lw']['var']):.1%} | {np.sqrt(w['gmv_unc_sample']['var']):.1%} | {np.sqrt(w['gmv_unc_lw']['var']):.1%} | {w['maxsharpe_sample']['sharpe']:.2f} | {w['maxsharpe_lw']['sharpe']:.2f} |")
        L.append("")
    return "\n".join(L)


def fig_estimation():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    e = EST["null"]; Ts = sorted(e["by_window"], key=int); x = [int(t) for t in Ts]
    for i, (k, lab) in enumerate([("gmv_sample", "long-only, sample"), ("gmv_lw", "long-only, Ledoit-Wolf"), ("gmv_unc_sample", "unconstrained, sample"), ("gmv_unc_lw", "unconstrained, Ledoit-Wolf")]):
        ax[0].plot(x, [np.sqrt(e["by_window"][t][k]["var"]) for t in Ts], color=C[i % 4], ls=["-", "--", "-.", ":"][i], lw=2, label=lab)
    ax[0].set_yscale("log"); ax[0].set_xlabel("estimation window T (days)"); ax[0].set_ylabel("realised volatility (true covariance)")
    ax[0].set_title("Minimum variance: realised risk"); ax[0].legend(frameon=False)
    for i, (k, lab) in enumerate([("maxsharpe_sample", "max Sharpe, sample means"), ("maxsharpe_lw", "max Sharpe, LW covariance")]):
        ax[1].plot(x, [e["by_window"][t][k]["sharpe"] for t in Ts], color=C[i], ls=["-", "--"][i], lw=2, label=lab)
    ax[1].axhline(e["sharpe_ew"], color=C[2], ls="-.", lw=2, label="equal weight (1/N)"); ax[1].axhline(e["sharpe_opt"], color=C[3], ls=":", lw=2, label="best possible")
    ax[1].set_xlabel("estimation window T (days)"); ax[1].set_ylabel("true Sharpe ratio"); ax[1].set_title("Maximum Sharpe: what estimation error costs (null world)"); ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(ROOT / "docs/fig_estimation.png", dpi=140); plt.close(fig)


def fig_forest(stn, sta):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    names = [n for n in stn if n != EW]
    for a, st, t in ((ax[0], stn, "Null world"), (ax[1], sta, "Planted alphas")):
        for i, n in enumerate(names):
            bad = st[n]["diff"] + 2 * st[n]["se"] < 0
            a.errorbar(st[n]["diff"], i, xerr=2 * st[n]["se"], fmt="o", color=C[1] if bad else C[0], capsize=3, lw=2)
        a.axvline(0, color="#888", ls="--"); a.set_title(f"{t}: Sharpe minus 1/N (±2 s.e.)"); a.grid(alpha=.25, axis="x")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names); ax[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(ROOT / "docs/fig_backtest.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    tn, stn = md_backtest("null", "Null world: no stock has an edge")
    ta, sta = md_backtest("alpha", "Planted alphas (sd 5%)")
    (ROOT / "docs/results.md").write_text(
        "# Results (generated by `python/scripts/make_report.py`; do not edit by hand)\n\n"
        f"Backtests: {BT['days']} simulated days per market, monthly rebalancing, window 252 days, cash at {BT['rf']:.0%}, Indian delivery costs. "
        "Differences against 1/N are paired on the same market; ± is two standard errors across markets.\n\n"
        + tn + "\n\n" + ta + "\n\n## Estimation error against the known truth\n\n" + md_estimation())
    fig_estimation(); fig_forest(stn, sta)
    print("wrote docs/results.md, docs/fig_estimation.png, docs/fig_backtest.png")
