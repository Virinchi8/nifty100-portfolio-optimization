import { lineChart, tableHtml } from './chart.js';
import { strategyStats, verdict, EW } from './stats.js';

const $ = (id) => document.getElementById(id);
const f2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : '–');
const sg = (x) => (Number.isFinite(x) ? (Math.abs(x) < 0.005 ? '0.00' : `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(2)}`) : '–');
const pct = (x, d = 1) => (Number.isFinite(x) ? `${(x * 100).toFixed(d)}%`.replace('-', '−') : '–');
const yearFrac = (iso) => { const d = new Date(`${iso}T00:00:00Z`); const y = d.getUTCFullYear(); return y + (d - Date.UTC(y, 0, 1)) / (Date.UTC(y + 1, 0, 1) - Date.UTC(y, 0, 1)); };
const TIPX = (dates) => (x) => dates.reduce((b, d) => (Math.abs(yearFrac(d) - x) < Math.abs(yearFrac(b) - x) ? d : b), dates[0]);
const WORLDS = {
  null: { label: 'Null: no stock has an edge', desc: 'Expected returns follow CAPM exactly, so no portfolio can beat the market portfolio in expectation except through estimation luck. Anything that looks good here is noise.' },
  alpha: { label: 'Planted alphas', desc: 'Each stock gets a persistent alpha drawn from N(0, 5%). The best possible Sharpe ratio is far above equal weighting, but the alphas are small next to the noise in a one-year estimate of a stock’s mean.' },
};
let EST, BT, estKey = 'null', btKey = 'null';

async function init() {
  try {
    [EST, BT] = await Promise.all(['data/estimation.json', 'data/backtest.json'].map((u) => fetch(u).then((r) => r.json())));
  } catch (e) {
    $('banner-t').textContent = 'Could not load the result files. Serve this folder over http (npm run serve) rather than opening the file directly.';
    return;
  }
  const tabs = (id, fn) => {
    $(id).innerHTML = Object.entries(WORLDS).map(([k, w], i) => `<button type="button" data-k="${k}" aria-pressed="${i === 0}">${w.label}</button>`).join('');
    $(id).addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { fn(b.dataset.k); drawAll(); } });
  };
  tabs('est-world', (k) => { estKey = k; }); tabs('bt-world', (k) => { btKey = k; });
  $('theme').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    drawAll();
  });
  let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(drawAll, 150); });
  $('banner-t').innerHTML = `<b>Simulated markets.</b> Every number here comes from markets simulated with a known true mean and covariance (${BT.worlds.null.length} markets of ${BT.days.toLocaleString('en-US')} days per world, 100 stocks), so that the right answer is known and luck can be separated from skill. Real-data results are not published yet and are not implied by anything on this page.`;
  $('how').innerHTML = HOW;
  drawAll();
}

function drawAll() {
  for (const [id, k] of [['est-world', estKey], ['bt-world', btKey]]) [...$(id).children].forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.k === k)));
  drawEstimation(); drawBacktest(); drawFindings();
}

// ---------------------------------------------------------------- estimation error
function drawEstimation() {
  const e = EST[estKey], Ts = Object.keys(e.by_window).map(Number).sort((a, b) => a - b);
  const W = (t) => e.by_window[t];
  const vol = (k) => Ts.map((t) => Math.sqrt(W(t)[k].var)), shp = (k) => Ts.map((t) => W(t)[k].sharpe);
  $('e-desc').textContent = `${WORLDS[estKey].desc} ${e.n_assets} stocks, ${e.seeds} simulated markets; the weights are estimated from the last T days and scored against the true covariance.`;
  lineChart($('chart-ev'), {
    series: [
      { name: 'Long-only, sample covariance', x: Ts, y: vol('gmv_sample') }, { name: 'Long-only, Ledoit–Wolf', x: Ts, y: vol('gmv_lw') },
      { name: 'Unconstrained, sample covariance', x: Ts, y: vol('gmv_unc_sample') }, { name: 'Unconstrained, Ledoit–Wolf', x: Ts, y: vol('gmv_unc_lw') },
    ],
    xlabel: 'Estimation window T (trading days)', ylabel: 'Realised volatility', aria: 'Realised volatility of minimum-variance portfolios against the estimation window',
    ylog: true, yTick: (t) => `${+(t * 100).toPrecision(2)}%`, xTick: (t) => `${Math.round(t)}`, tipX: (x) => `T = ${x} days`, yFmt: pct,
  });
  lineChart($('chart-es'), {
    series: [
      { name: 'Max Sharpe, sample means', x: Ts, y: shp('maxsharpe_sample') }, { name: 'Max Sharpe, Ledoit–Wolf covariance', x: Ts, y: shp('maxsharpe_lw') },
      { name: 'Equal weight (1/N)', x: Ts, y: Ts.map(() => e.sharpe_ew) }, { name: 'Best possible (true μ and Σ)', x: Ts, y: Ts.map(() => e.sharpe_opt) },
    ],
    xlabel: 'Estimation window T (trading days)', ylabel: 'True Sharpe ratio', aria: 'True Sharpe ratio of estimated maximum-Sharpe portfolios against the estimation window',
    yTick: (t) => t.toFixed(2), xTick: (t) => `${Math.round(t)}`, tipX: (x) => `T = ${x} days`, yFmt: f2,
  });
  const w = W(252);
  $('es-desc').textContent = `At a one-year window: maximum Sharpe from sample means reaches a true Sharpe of ${f2(w.maxsharpe_sample.sharpe)}, equal weighting ${f2(e.sharpe_ew)}, and the best possible portfolio ${f2(e.sharpe_opt)}.`;
  $('tbl-est').innerHTML = tableHtml(
    ['Window T', 'LW shrinkage δ', 'Condition no. sample', 'Condition no. LW', 'Vol long-only sample', 'Vol long-only LW', 'Vol risk parity', 'Vol uncon. sample', 'Vol uncon. LW', 'Sharpe max-Sharpe sample', 'Sharpe max-Sharpe LW'],
    Ts.map((t) => [t, f2(W(t).delta), W(t).cond_sample.toExponential(1), W(t).cond_lw.toFixed(0), pct(Math.sqrt(W(t).gmv_sample.var)), pct(Math.sqrt(W(t).gmv_lw.var)), pct(Math.sqrt(W(t).erc_lw.var)), pct(Math.sqrt(W(t).gmv_unc_sample.var)), pct(Math.sqrt(W(t).gmv_unc_lw.var)), f2(W(t).maxsharpe_sample.sharpe), f2(W(t).maxsharpe_lw.sharpe)]), 'small');
}

// ---------------------------------------------------------------- backtests
function forest(host, rows) {
  const W = 760, rowH = 30, M = { l: 250, r: 20, t: 8, b: 30 }, H = M.t + rows.length * rowH + M.b, pw = W - M.l - M.r;
  const lo = Math.min(0, ...rows.map((r) => r.d - 2 * r.se)) - 0.04, hi = Math.max(0, ...rows.map((r) => r.d + 2 * r.se)) + 0.04;
  const sx = (v) => M.l + ((v - lo) / (hi - lo)) * pw;
  let s = `<svg class="forest" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sharpe ratio difference against equal weight, with two-standard-error bars">`;
  const step = (hi - lo) > 1 ? 0.5 : 0.1;
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) s += `<line class="grid-l" x1="${sx(t)}" x2="${sx(t)}" y1="${M.t}" y2="${H - M.b}"/><text class="dim" x="${sx(t)}" y="${H - 10}" text-anchor="middle">${sg(t)}</text>`;
  s += `<line class="zero" x1="${sx(0)}" x2="${sx(0)}" y1="${M.t}" y2="${H - M.b}"/>`;
  rows.forEach((r, i) => {
    const y = M.t + i * rowH + rowH / 2, bad = r.d + 2 * r.se < 0;
    s += `<g class="${bad ? 'bad' : ''}"><text x="${M.l - 10}" y="${y + 4}" text-anchor="end">${r.name}</text><line class="bar" x1="${sx(r.d - 2 * r.se)}" x2="${sx(r.d + 2 * r.se)}" y1="${y}" y2="${y}"/><circle class="dot" cx="${sx(r.d)}" cy="${y}" r="5"><title>${r.name}: ${sg(r.d)} ± ${(2 * r.se).toFixed(2)}</title></circle></g>`;
  });
  host.innerHTML = s + '</svg>';
}

function drawBacktest() {
  const runs = BT.worlds[btKey], st = strategyStats(runs), names = Object.keys(st);
  $('b-desc').textContent = `${WORLDS[btKey].desc} ${runs.length} simulated markets, each ${BT.days.toLocaleString('en-US')} days; the first 300 days are warm-up. Monthly rebalancing, fixed parameters chosen before looking at any result, Indian delivery costs, cash earns ${pct(BT.rf, 0)}.`;
  forest($('forest'), names.filter((n) => n !== EW).map((n) => ({ name: n, d: st[n].diff, se: st[n].se })));
  const show = [EW, 'Min variance, Ledoit-Wolf', 'Max Sharpe, Ledoit-Wolf', 'K-Means + GA (max Sharpe)'];
  const med = (arr) => { const s = [...arr].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  const dates = runs[0].dates, ds = dates.map(yearFrac);
  lineChart($('chart-eq'), {
    series: show.map((n) => ({ name: n, x: ds, y: dates.map((_, i) => med(runs.map((r) => r.strategies[n].curve[i]))) })),
    xlabel: 'Year (synthetic calendar)', ylabel: 'Growth of 1, median across markets (after costs)', aria: 'Median equity curves of four strategies',
    ylog: true, yTick: (t) => `${+t.toPrecision(2)}`, xTick: (t) => t.toFixed(0), tipX: TIPX(dates), yFmt: (y) => `${y.toFixed(2)}x`,
  });
  $('tbl-bt').innerHTML = tableHtml(
    ['Strategy', 'Sharpe<span class="unit">mean (sd across markets)</span>', 'vs 1/N<span class="unit">paired difference ± 2 s.e.</span>', 'Beat 1/N<span class="unit">markets</span>', 'Volatility', 'Max drawdown', 'Turnover<span class="unit">one-way, per year</span>', 'Cost drag<span class="unit">per year</span>'],
    names.map((n) => { const s = st[n]; return [n, `${f2(s.sharpe)} <span class="sub2">(${f2(s.sharpeSd)})</span>`, n === EW ? '–' : `${sg(s.diff)} ± ${(2 * s.se).toFixed(2)}`, n === EW ? '–' : `${s.wins}/${s.n}`, pct(s.vol), pct(s.maxDd), f2(s.turn), pct(s.cost, 2)]; }), 'small');
}

// ---------------------------------------------------------------- findings (generated from the data)
function drawFindings() {
  const sN = strategyStats(BT.worlds.null), sA = strategyStats(BT.worlds.alpha), n = BT.worlds.null.length;
  const wN = EST.null.by_window[252], wA = EST.alpha.by_window[252], w60 = EST.null.by_window[60];
  const cmp = (s, name) => `${sg(s[name].diff)} ± ${(2 * s[name].se).toFixed(2)} (${verdict(s[name].diff, s[name].se)} 1/N)`;
  const L = [];
  const recov = (wA.maxsharpe_sample.sharpe - EST.alpha.sharpe_ew) / (EST.alpha.sharpe_opt - EST.alpha.sharpe_ew);
  L.push(`<b>Maximum Sharpe with estimated means does not reliably beat 1/N.</b> With a one-year window the true Sharpe of the sample-mean portfolio is ${f2(wN.maxsharpe_sample.sharpe)} against ${f2(EST.null.sharpe_ew)} for equal weighting when nothing can be found. ${recov > 0 ? `Even with planted alphas it recovers ${(recov * 100).toFixed(0)}% of the available improvement over 1/N` : `With planted alphas it is still ${wA.maxsharpe_sample.sharpe < EST.alpha.sharpe_ew ? 'below' : 'close to'} 1/N (${f2(wA.maxsharpe_sample.sharpe)} vs ${f2(EST.alpha.sharpe_ew)})`}, because a stock’s mean return cannot be pinned down from a year of data. In the backtests its Sharpe difference to 1/N is ${cmp(sN, 'Max Sharpe, Ledoit-Wolf')} in the null world and ${cmp(sA, 'Max Sharpe, Ledoit-Wolf')} with planted alphas, at a turnover of ${f2(sN['Max Sharpe, Ledoit-Wolf'].turn)} (one-way, per year) against ${f2(sN[EW].turn)} for 1/N.`);
  const rCov = Math.sqrt(w60.gmv_sample.var) / Math.sqrt(w60.gmv_lw.var), rUnc = Math.sqrt(w60.gmv_unc_sample.var) / Math.sqrt(w60.gmv_unc_lw.var);
  L.push(`<b>The covariance estimator mostly matters when shorting is allowed.</b> With 60 days for 100 stocks the long-only optimiser using the raw sample covariance has ${rCov < 1.05 ? 'almost the same' : 'higher'} realised volatility as with Ledoit–Wolf (${pct(Math.sqrt(w60.gmv_sample.var))} vs ${pct(Math.sqrt(w60.gmv_lw.var))}); the long-only constraint already does most of the cleaning. Without that constraint the sample version is ${rUnc.toFixed(0)} times as volatile (${pct(Math.sqrt(w60.gmv_unc_sample.var), 0)} vs ${pct(Math.sqrt(w60.gmv_unc_lw.var))}), since the sample matrix is singular when there are fewer days than stocks.`);
  const mv = 'Min variance, Ledoit-Wolf';
  L.push(`<b>Minimum variance cuts risk, not necessarily risk-adjusted return.</b> It lowers volatility to ${(sN[mv].volRatio * 100).toFixed(0)}% of equal weight’s and the drawdown from ${pct(sN[EW].maxDd, 0)} to ${pct(sN[mv].maxDd, 0)}, but its Sharpe difference to 1/N is ${cmp(sN, mv)} in the null world and ${cmp(sA, mv)} with planted alphas. Under CAPM, lower risk earns lower return, so the Sharpe ratio need not improve; a real market that rewards low-volatility stocks could differ, and only real data can say.`);
  const kg = 'K-Means + GA (max Sharpe)', kv = 'K-Means + GA (min variance)';
  const kBehind = [kg, kv].every((x) => sN[x].diff < 0 && sA[x].diff < 0), kSure = [kg, kv].every((x) => verdict(sN[x].diff, sN[x].se) === 'worse than' && verdict(sA[x].diff, sA[x].se) === 'worse than');
  L.push(`<b>The K-Means + genetic-algorithm pipeline ${kSure ? 'is clearly worse than' : kBehind ? 'trails, and does not beat,' : 'does not reliably beat'} the equal-weight benchmark here.</b> Sharpe difference to 1/N: ${cmp(sN, kg)} and ${cmp(sA, kg)} for the max-Sharpe version; ${cmp(sN, kv)} and ${cmp(sA, kv)} for the min-variance version, with annual turnover of ${f2(sN[kg].turn)} and ${f2(sN[kv].turn)} and cost drag of ${pct(sN[kg].cost, 1)} and ${pct(sN[kv].cost, 1)} a year. Picking the best-Sharpe stock per cluster picks last year’s luck, and a genetic algorithm only approximates a problem that exact solvers (minimum variance is a convex quadratic programme) solve directly.`);
  const bl = 'Black-Litterman (momentum view)', rp = 'Risk parity';
  L.push(`<b>Black–Litterman is only as good as its views.</b> A mechanical momentum view has no edge in these worlds: ${cmp(sN, bl)} in the null world. <b>Risk parity</b> is the quiet one: ${cmp(sN, rp)} and ${cmp(sA, rp)}, at an annual turnover of ${f2(sN[rp].turn)}, because inverse-volatility-type weights are stable.`);
  const beat = Object.keys(sN).filter((x) => x !== EW && sN[x].diff - 2 * sN[x].se > 0);
  L.push(`<b>“Optimised portfolios outperform the index” is not a safe general claim.</b> In the null world, ${beat.length === 0 ? `none of the eight strategies beats equal weight by more than two standard errors across ${n} markets` : `only ${beat.join(', ')} beat equal weight by more than two standard errors across ${n} markets`}. A published backtest of one market, one period and one tuned configuration cannot distinguish skill from the spread of outcomes shown in the table (a standard deviation of about ${f2(sN[EW].sharpeSd)} in Sharpe across markets for the same strategy).`);
  $('finds').innerHTML = L.map((x) => `<li>${x}</li>`).join('');
}

const HOW = `
<h3>What is real</h3>
<ul><li>The optimisers, covariance estimators, K-Means, genetic algorithm and the backtest engine are written out in the repository and tested against closed forms, optimality (KKT) conditions and scikit-learn; 27 deliberately broken versions are all caught.</li>
<li>Costs are the Indian delivery schedule (STT, exchange, SEBI, stamp, DP, GST) plus an assumed spread and square-root impact, applied to every trade, with fills at the next open.</li></ul>
<h3>What is simulated</h3>
<ul><li>All results on this page are from simulated markets with constant covariance and CAPM expected returns. That is kind to the optimisers (real covariances move), so their real-world estimation errors will be at least as large as shown.</li>
<li>Real NSE data and the replication of the IEEE Access paper are not shown here until they are run and checked.</li></ul>
<h3>What is a proxy</h3>
<ul><li>“Nifty 100” is replaced by the 100 most liquid stocks by trailing traded value, reconstituted twice a year, because market capitalisation is not in the free daily price files. Market-cap weights are replaced by liquidity weights.</li></ul>`;

init();
