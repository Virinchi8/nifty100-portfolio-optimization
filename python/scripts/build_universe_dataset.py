#!/usr/bin/env python3
"""NSE bhavcopy folder -> prices_liquid100.csv (split-adjusted, point-in-time liquidity top-100) + report.

    python scripts/build_universe_dataset.py --bhav nse_bhav --out data/real
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester.bhavcopy import parse_text  # noqa: E402
from backtester.market import save_prices_csv  # noqa: E402
from portfolio.data import build_universe  # noqa: E402
from datetime import date  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bhav", required=True); ap.add_argument("--out", default="data/real")
    ap.add_argument("--size", type=int, default=100); ap.add_argument("--lookback", type=int, default=126)
    a = ap.parse_args()
    days = {date.fromisoformat(f.stem): parse_text(f.read_text(encoding="utf-8"))
            for f in sorted(Path(a.bhav).expanduser().glob("*.csv"))}
    if not days:
        sys.exit("no .csv files found")
    m, adjs, rep = build_universe(days, size=a.size, lookback=a.lookback)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_prices_csv(m, str(out / "prices_liquid100.csv"))
    lines = [f"days: {rep['days']} ({min(days)} .. {max(days)})", f"symbols in files: {rep['symbols_in_file']}",
             f"symbols ever in the liquidity top-{a.size}: {rep['symbols_ever_ranked']}",
             f"first day with members: {rep['first_member_day']}   median members/day: {rep['members_per_day_median']}",
             f"corporate-action adjustments applied (>2%): {len(adjs)}",
             "NOTE: universe = trailing-turnover ranking, a proxy for Nifty 100, not the index."]
    for x in adjs:
        lines.append(f"  adj {x.symbol:12s} {x.date} factor {x.factor:.4f}")
    (out / "report_liquid100.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
