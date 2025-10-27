# Volatility Surface + Hedged PnL (SVI, optional Heston)

Self-directed project focused on calibrating arbitrage-free implied volatility (IV) surfaces and evaluating delta / vega-hedged mispricing strategies. Designed for a ≤3 week timeline with a 6–8 page report deliverable.

## Highlights

- Fits raw SVI (Stochastic Volatility Inspired) parameters per expiry with static-arbitrage checks.
- Optional Heston calibration module (Fourier/characteristic-function pricing scaffold).
- Data pipeline for daily option chains (cleaning, mid-quotes, IV computation, log-moneyness bucketing).
- Mispricing screen and delta-hedged backtest with transaction costs, turnover, and risk controls.
- Diagnostics: smile/term-structure plots, arb violation flags, hedged PnL analytics.

## Quick Start

### 1. Environment

```bash
cd self
python -m venv .venv
source .venv/bin/activate
pip install -U numpy pandas scipy pyarrow matplotlib pyyaml
```

Optional (Heston, plotting in notebooks): `pip install jupyter plotly`.

### 2. Synthetic demo run

```bash
python scripts/run_demo.py --config configs/demo.yaml
```

Outputs live under `runs/demo/` with fitted SVI parameters, diagnostics, and hedged PnL summary.

### 3. Replace with real data

Implement data download in `scripts/download_data.py` or drop cleaned Parquet files in `data/`. Update YAML config with paths and calendars.

## Repository Layout

- `data/` – placeholder for option chains, underlying, rates.
- `configs/` – YAML configs for calibration/backtest scenarios.
- `scripts/` – CLI tools for ingest, calibration, hedged PnL runs, report export.
- `src/volsurf/` – Python package with modules: data, preprocessing, svi, heston, hedging, metrics, plotting, report.
- `REPORT.md` – research note template (6–8 pages) with equations and tables to fill in.
- `RESUME_BULLETS.md` – two polished resume bullets.

## Deliverables Checklist

- [ ] Arbitrage-free SVI calibration (vertical convexity + calendar monotonicity enforced).
- [ ] Optional Heston calibration (Fourier pricing) for comparison.
- [ ] Mispricing screen + delta/vega-hedged PnL with transaction costs.
- [ ] Diagnostics: IV RMSE vs BSM, smile/term plots, hedged PnL stats, turnover, max DD.
- [ ] 6–8 page PDF report built from `REPORT.md`.

See `REPORT.md` for structure and `scripts/generate_report.py` for export scaffolding.
