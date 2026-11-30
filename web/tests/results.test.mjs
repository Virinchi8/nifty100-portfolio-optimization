import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const EST = JSON.parse(readFileSync(new URL('../data/estimation.json', import.meta.url)));
const BT = JSON.parse(readFileSync(new URL('../data/backtest.json', import.meta.url)));

test('estimation results: both worlds, every window, all variances positive and Sharpe below the optimum', () => {
  for (const k of ['null', 'alpha']) {
    const e = EST[k];
    assert.ok(e.seeds >= 10 && e.n_assets === 100);
    assert.ok(e.sharpe_opt >= e.sharpe_ew - 1e-9);
    for (const [T, w] of Object.entries(e.by_window)) {
      assert.ok(+T >= 60 && w.delta >= 0 && w.delta <= 1);
      for (const key of ['gmv_sample', 'gmv_lw', 'erc_lw', 'gmv_unc_sample', 'gmv_unc_lw', 'maxsharpe_sample', 'maxsharpe_lw']) {
        assert.ok(w[key].var > 0, `${k} T=${T} ${key}`);
        assert.ok(w[key].sharpe <= e.sharpe_opt + 1e-9, `${k} T=${T} ${key} cannot beat the true optimum`);
      }
      // the optimum long-only GMV is the floor for any long-only portfolio's true variance
      assert.ok(w.gmv_lw.var >= e.var_opt - 1e-9 && w.gmv_sample.var >= e.var_opt - 1e-9);
      assert.ok(w.gmv_unc_lw.var >= e.var_opt_unc - 1e-9);
    }
  }
});

test('backtest results: aligned curves, CI brackets and a common benchmark in every market', () => {
  for (const k of ['null', 'alpha']) {
    assert.equal(BT.worlds[k].length, BT.seeds);
    for (const run of BT.worlds[k]) {
      const names = Object.keys(run.strategies);
      assert.ok(names.includes('Equal weight (1/N)') && names.length === 9);
      for (const n of names) {
        const s = run.strategies[n];
        assert.equal(s.curve.length, run.dates.length);
        assert.equal(s.curve[0], 1);
        assert.ok(s.curve.every((x) => x > 0 && Number.isFinite(x)));
        assert.ok(s.sharpe_lo < s.sharpe && s.sharpe < s.sharpe_hi, `${n}: CI must bracket the estimate`);
        assert.ok(s.max_dd <= 0 && s.max_dd > -1 && s.cost_drag_pa >= 0 && s.turnover_pa >= 0);
      }
    }
  }
});

test('paired differences use the same market for strategy and benchmark', () => {
  const runs = BT.worlds.null;
  for (const r of runs) assert.ok(r.seed >= 0 && r.alpha_sd === 0);
  assert.deepEqual(runs.map((r) => r.seed), [...Array(runs.length).keys()]);
  assert.ok(BT.worlds.alpha.every((r) => r.alpha_sd > 0));
});
