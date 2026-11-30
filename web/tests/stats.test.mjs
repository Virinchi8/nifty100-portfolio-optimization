import test from 'node:test';
import assert from 'node:assert/strict';
import { strategyStats, verdict, EW } from '../src/stats.js';
import { mean, std } from '../src/metrics.js';

const mk = (ew, a) => ({ strategies: {
  [EW]: { sharpe: ew, vol: 0.2, max_dd: -0.3, turnover_pa: 0.1, cost_drag_pa: 0.001 },
  A: { sharpe: a, vol: 0.1, max_dd: -0.2, turnover_pa: 1, cost_drag_pa: 0.01 },
} });

test('paired difference is computed market by market, not from the two means', () => {
  const runs = [mk(0.3, 0.5), mk(0.1, 0.2), mk(0.5, 0.4), mk(0.2, 0.6)];
  const s = strategyStats(runs).A, d = [0.2, 0.1, -0.1, 0.4];
  assert.ok(Math.abs(s.diff - mean(d)) < 1e-12);
  assert.ok(Math.abs(s.se - std(d) / 2) < 1e-12);      // sqrt(4) = 2
  assert.equal(s.wins, 3);
  assert.ok(Math.abs(s.volRatio - 0.5) < 1e-12);
  const e = strategyStats(runs)[EW];
  assert.equal(e.diff, 0); assert.equal(e.se, 0);
});

test('verdict uses two standard errors', () => {
  assert.equal(verdict(0.10, 0.04), 'better than');
  assert.equal(verdict(0.10, 0.05), 'not distinguishable from');
  assert.equal(verdict(-0.10, 0.04), 'worse than');
  assert.equal(verdict(0, 0.1), 'not distinguishable from');
});

test('the shared benchmark is the paired reference in every market', () => {
  const runs = [mk(0.3, 0.3), mk(0.4, 0.4)];
  assert.equal(strategyStats(runs).A.diff, 0);
});
