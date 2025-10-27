# Research Note — Volatility Surface + Hedged PnL

Author: [Your Name]
Timeline: ≤ 3 weeks

## 1. Objective
- Fit an arbitrage-free implied volatility (IV) surface (SVI baseline; optional Heston) for a liquid index.
- Generate delta- and vega-hedged PnL from detected mispricings vs fitted surface.

## 2. Data & Pre-processing
- Daily option chains (symbol, expiry, strike, call/put mids, volumes, open interest).
- Underlying forward prices, risk-free rates, dividends.
- Cleaning steps: filter bad ticks, compute mid-quotes, winsorize outliers, enforce monotone call price + convexity.
- Transform strike to log-moneyness `k = ln(K / F)`; bucket expiries.
- Compute Black-Scholes IVs (`scipy.optimize.brentq` or analytic approximations).

## 3. Model
### 3.1 SVI Parameterization
For each expiry:

```
w(k) = a + b * (ρ * (k - m) + sqrt((k - m)^2 + σ^2))
```

Constraints: `b > 0`, `σ > 0`, `|ρ| < 1`.

### 3.2 Static-Arbitrage Checks
- Vertical convexity: total variance convex in log-moneyness.
- Calendar monotonicity: total variance non-decreasing in expiry.
- Penalty terms in objective plus post-fit rejection logic.

### 3.3 Optional Heston Calibration
- Characteristic function pricing (Fourier/FFT) for calls.
- Levenberg-Marquardt / trust-constrained optimizer.
- Use SVI parameters as initialization hints for Heston.

## 4. Calibration Procedure
- Robust loss on total variance (Huber / weighted least squares).
- Warm start from previous day; fallback to global initial guess.
- Optimizer: `scipy.optimize.least_squares` with bounds and penalties.
- Diagnostics: wings (k → ±∞), smile dynamics (Δ in a,b,ρ,m,σ), term-structure stability.

## 5. Mispricing & Hedged Strategy
- Mispricing screen: |market IV − fitted IV| > threshold (bps) and liquidity filters.
- Construct delta-hedged trades; optionally stack to vega-flat baskets across expiries.
- Discrete hedging (daily or intra-day), with borrow costs, financing, and execution slippage.
- Risk controls: cap gross/ net exposure, kill-switch on vol spikes.

## 6. Validation & Backtest
- Walk-forward OOS: refit surface daily, evaluate next-day trades.
- Metrics: IV RMSE vs BSM baseline, hedged PnL, t-stat, max drawdown, turnover.
- Stress tests: vol regime buckets (low/med/high), liquidity (volume deciles), moneyness bands.

## 7. Results Summary (fill in after experiments)
- IV RMSE improvement: `ΔRMSE = ____%` vs BSM.
- Hedged PnL: `mean = ___`, `t-stat = ___`, `max DD = ___`, `turnover = ___`.
- Static-arb violations: `count = ___ (target: 0)`.
- Optional Heston comparison.

## 8. Diagnostics & Plots
- Smile snapshots (market vs fitted) across maturities.
- Term-structure of variance, wing extrapolations.
- Mispricing histograms, hedged PnL distributions, cumulative PnL.
- Turnover vs Sharpe scatter.

## 9. Conclusion & Next Steps
- Summary of alpha durability, execution feasibility, risk considerations.
- Future work: higher-frequency hedging, SSVI, dynamic Heston, machine-learning overlays.

## Appendices
- A. Data schema & filters
- B. Optimization settings & penalties
- C. Hedging transaction-cost model
- D. Sensitivity analyses (thresholds, hedging frequency)

