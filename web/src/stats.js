import { mean, std } from './metrics.js';

export const EW = 'Equal weight (1/N)';

// Paired statistics over simulated markets: each strategy is compared with 1/N on the SAME market.
export function strategyStats(runs) {
  const names = Object.keys(runs[0].strategies), n = runs.length, out = {};
  for (const name of names) {
    const sh = runs.map((r) => r.strategies[name].sharpe);
    const diff = runs.map((r) => r.strategies[name].sharpe - r.strategies[EW].sharpe);
    const g = (k) => mean(runs.map((r) => r.strategies[name][k]));
    out[name] = {
      n, sharpe: mean(sh), sharpeSd: std(sh), diff: mean(diff), se: name === EW ? 0 : std(diff) / Math.sqrt(n),
      wins: diff.filter((d) => d > 0).length, vol: g('vol'), maxDd: g('max_dd'), turn: g('turnover_pa'), cost: g('cost_drag_pa'),
      volRatio: mean(runs.map((r) => r.strategies[name].vol / r.strategies[EW].vol)),
    };
  }
  return out;
}
export const verdict = (d, se) => (d - 2 * se > 0 ? 'better than' : d + 2 * se < 0 ? 'worse than' : 'not distinguishable from');

