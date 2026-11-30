# The mathematics, derived

Notation: `N` assets, `w` weights, `μ` expected returns, `Σ` covariance, `1` a vector of ones, `r_f` the
risk-free rate. Each result below is checked numerically in `python/tests/test_optimizers.py`.

## 1. Minimum variance

Minimise `w'Σw` subject to `1'w = 1`. Lagrangian `L = ½ w'Σw − λ(1'w − 1)`.

    ∂L/∂w = Σw − λ1 = 0   ⇒   w = λ Σ⁻¹1
    1'w = 1               ⇒   λ = 1 / (1'Σ⁻¹1)
    w* = Σ⁻¹1 / (1'Σ⁻¹1),     σ²_min = 1 / (1'Σ⁻¹1)

Every asset has the same marginal risk, `(Σw)_i = λ`. With `w ≥ 0` the Karush–Kuhn–Tucker conditions
add: `(Σw)_i = λ` where `w_i > 0`, and `(Σw)_i ≥ λ` where `w_i = 0` (an excluded asset would add at
least as much marginal risk as the common level). `kkt_min_variance` in the tests checks exactly this.

**Why the sample version is dangerous.** `Σ⁻¹` is dominated by the *smallest* eigenvalues of `Σ`, and a
sample covariance estimated from `T` observations has its smallest eigenvalues biased toward zero (for
`T ≤ N` they are exactly zero and the matrix is singular). The optimiser seeks the directions that look
risk-free in the sample, and these are noise. With N = 100 and T = 60 the unconstrained sample optimiser had a root-mean-square *realised* volatility of
about 280% across 40 simulated markets (the matrix is singular, so the solution is arbitrary and
heavy-tailed), against 11% after Ledoit–Wolf shrinkage, whose unconstrained optimum is 7.7%
(`python/scripts/exp_estimation.py`, `web/data/estimation.json`).

## 2. Maximum Sharpe (tangency) portfolio

Maximise `(μ'w − r_f)/√(w'Σw)`. Let `m = μ − r_f1`. Sharpe is unchanged if `w` is rescaled (when the
excess return is measured as `m'w`), so set `y = w/(m'w)`: minimise `y'Σy` subject to `m'y = 1`.

    L = ½ y'Σy − λ(m'y − 1)   ⇒   y = λ Σ⁻¹m   ⇒   w* ∝ Σ⁻¹m

With a diagonal `Σ` this is `w_i ∝ (μ_i − r_f)/σ_i²`, which the tests use as the reference. Note `w* ∝ Σ⁻¹m`:
errors in `μ` enter *linearly* and are multiplied by `Σ⁻¹`, so the largest weights go to whichever assets
have the luckiest sample mean. Means are far harder to estimate than covariances: the standard error of a
mean is `σ/√T` regardless of how many assets there are, and for a stock with σ = 25% and T = 1 year it
is 25 percentage points, larger than any plausible true premium.

## 3. Mean–variance utility and reverse optimisation

Maximise `μ'w − (δ/2) w'Σw`, `1'w = 1`: `w* = (1/δ) Σ⁻¹(μ − λ1)`.
Reverse optimisation inverts this: if the market portfolio `w_m` is optimal for an unconstrained investor,
the returns that make it so are `π = δ Σ w_m` (`test_reverse_optimisation_recovers_market_weights`).

## 4. Black–Litterman

Prior `μ ~ N(π, τΣ)`. Views `Pμ = q + ε`, `ε ~ N(0, Ω)`. Both are Gaussian, so the posterior mean is the
precision-weighted average (the same algebra as combining two noisy measurements):

    μ_BL = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ [(τΣ)⁻¹π + P'Ω⁻¹q]

Equivalent form (matrix-inversion lemma): `μ_BL = π + τΣP'(PτΣP' + Ω)⁻¹(q − Pπ)`, i.e. *move the prior
toward the views by a gain that is large when the view is confident and small when it is not*. Limits that
the tests assert: `Ω → ∞` gives `π`; `Ω → 0` forces `Pμ_BL = q`.
`Ω = diag(PτΣP')/c` (He & Litterman) makes each view as uncertain as the prior is about that portfolio,
divided by a confidence `c`.

## 5. Risk parity (equal risk contribution)

Risk contribution of asset `i`: `RC_i = w_i (Σw)_i / √(w'Σw)`; they sum to the portfolio volatility
(Euler's theorem for the homogeneous degree-1 function `√(w'Σw)`). ERC asks `RC_i = 1/N` of the total.
Spinu (2013): the strictly convex problem

    min_y  ½ y'Σy − Σ_i b_i log y_i

has the first-order condition `(Σy)_i = b_i / y_i`, i.e. `y_i(Σy)_i = b_i`. Hence `w = y/1'y` has risk
contributions proportional to the budget `b`. We solve it by Newton's method (gradient `Σy − b/y`,
Hessian `Σ + diag(b/y²)`, backtracking to keep `y > 0`). For uncorrelated assets the solution is `w ∝ 1/σ`.

## 6. Ledoit–Wolf shrinkage (identity target)

Choose `Σ̂ = δ·mI + (1−δ)·S`, `m = tr(S)/N`, minimising expected `‖Σ̂ − Σ‖²`. The optimal `δ` is the ratio
of the estimation error of `S` to its distance from the target, `δ = b²/d²`, where

    d² = ‖S − mI‖²/N,    b̄² = (1/T²) Σ_t ‖x_t x_t' − S‖²/N,    b² = min(b̄², d²)

and `x_t` are the demeaned observations. The sum has the closed form
`Σ_t‖x_t x_t' − S‖² = Σ_t‖x_t‖⁴ − T‖S‖²` (cross term `Σ_t x_t'Sx_t = T·tr(S²)`), so no `T×N×N` array is
built. The implementation matches `sklearn.covariance.ledoit_wolf` to 1e-10 in `tests/test_covariance.py`.

## 7. Why a long-only constraint helps (Jagannathan & Ma, 2003)

Imposing `w ≥ 0` is algebraically the same as optimising with a *modified* covariance matrix
`Σ̃ = Σ + (λ1' + 1λ')` with `λ ≥ 0` the multipliers of the constraints: it lowers the largest estimated
covariances and so acts like shrinkage. This is why, in our simulation, the long-only optimiser is much
less sensitive to the covariance estimator than the unconstrained one.
