#!/usr/bin/env python3
"""Interactive demo runner for the volatility surface toolkit.

Generates synthetic chain data if needed, runs preprocessing, calibrates
SVI and SSVI, performs sanity checks, computes hedged PnL and capacity,
and writes summaries to the configured output directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from volsurf.preprocess.clean import PreprocessConfig, prepare_chain
from volsurf.calibration.svi import SVIConfig, calibrate_surface, svi_total_variance
from volsurf.calibration.ssvi import calibrate_ssvi_surface, ssvi_total_variance
from volsurf.calibration.arb import vertical_convexity_check, calendar_monotonicity_check
from volsurf.hedging.pnl import HedgingConfig, hedged_pnl, capacity_curve
from volsurf.validation.buckets import bucketed_rmse, validate_no_leakage
from volsurf.metrics.core import rmse, t_stat, max_drawdown
from volsurf.report.summarize import write_summary


def synthetic_data(output: Path, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=10, freq="D")
    rows = []
    for dt in dates:
        for expiry in pd.date_range(dt + pd.Timedelta(days=30), periods=3, freq="30D"):
            fwd = 100 * np.exp(0.01 * (expiry - dt).days / 365)
            tau = (expiry - dt).days / 365
            for k in np.linspace(80, 120, 15):
                logm = np.log(k / fwd)
                base_iv = 0.2 + 0.05 * logm + 0.1 * np.exp(-abs(logm))
                noise = rng.normal(0, 0.01)
                iv = base_iv + noise
                rows.append({
                    "date": dt,
                    "expiry": expiry,
                    "strike": k,
                    "option_type": "C",
                    "bid": 1.0,
                    "ask": 1.2,
                    "volume": 100,
                    "open_interest": 1000,
                    "fwd": fwd,
                    "tau": tau,
                    "rate": 0.01,
                    "div": 0.0,
                    "iv": max(iv, 0.05),
                    "log_moneyness": logm,
                    "mid": 1.1,
                })
    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    args = ap.parse_args()

    with open(args.config, "r") as fh:
        cfg = yaml.safe_load(fh)

    out_dir = Path(cfg.get("output_dir", "runs/demo"))
    chain_path = Path(cfg["data"]["chain"])
    if not chain_path.exists():
        df = synthetic_data(chain_path, seed=cfg.get("seed", 42))
    else:
        df = pd.read_parquet(chain_path)

    # Preprocess (already synthetic cleaned but run pipeline for completeness)
    prep_cfg = PreprocessConfig(**cfg.get("preprocess", {}))
    df = prepare_chain(df, prep_cfg)

    # Leakage sanity (demo)
    assert validate_no_leakage(df), "Leakage checks failed: non-monotone dates or negative tenors"

    # SVI calibration
    svi_cfg = SVIConfig(**cfg.get("svi", {}))
    params = calibrate_surface(df, svi_cfg)

    # Diagnostics
    k_grid = np.linspace(-0.5, 0.5, 50)
    taus = {pd.Timestamp(exp): df[df["expiry"] == exp]["tau"].iloc[0] for exp in params.keys()}
    vertical_ok = all(vertical_convexity_check(k_grid, p) for p in params.values())
    calendar_ok = calendar_monotonicity_check(k_grid, params, taus)

    # Fit IV for trades (use SVI to evaluate)
    iv_fit = []
    for _, row in df.iterrows():
        p = params[pd.Timestamp(row["expiry"])]
        tot_var = svi_total_variance(np.array([row["log_moneyness"]]), p)
        iv_fit.append(np.sqrt(tot_var[0] / row["tau"]))
    df["iv_fit"] = iv_fit

    # SSVI calibration and comparison
    import time
    t0 = time.perf_counter()
    ssvi_params = calibrate_ssvi_surface(df)
    t1 = time.perf_counter()
    iv_fit_ssvi = []
    for _, row in df.iterrows():
        p = ssvi_params[pd.Timestamp(row["expiry"])]
        w = ssvi_total_variance(np.array([row["log_moneyness"]]), p)
        iv_fit_ssvi.append(np.sqrt(w[0] / row["tau"]))
    df["iv_fit_ssvi"] = iv_fit_ssvi

    # Mispricing hedged PnL
    hedging_cfg = HedgingConfig(**cfg.get("hedging", {}))
    pnl_series = hedged_pnl(df, hedging_cfg)

    # Capacity curve (simple) based on spread proxy and signal edge
    cap = capacity_curve(spread=df["spread"], signal=(df["iv"] - df["iv_fit"]).abs(), fees_bps=hedging_cfg.fee_bps)

    bsm_baseline = np.full_like(df["iv"].to_numpy(), df["iv"].mean())
    rmse_svi = rmse(df["iv"].to_numpy(), df["iv_fit"].to_numpy())
    rmse_ssvi = rmse(df["iv"].to_numpy(), df["iv_fit_ssvi"].to_numpy())
    rmse_bsm = rmse(df["iv"].to_numpy(), bsm_baseline)
    improvement = (rmse_bsm - rmse_svi) / rmse_bsm * 100 if rmse_bsm > 0 else 0.0
    metrics = {
        "iv_rmse_svi": rmse_svi,
        "iv_rmse_ssvi": rmse_ssvi,
        "iv_rmse_bsm": rmse_bsm,
        "iv_rmse_improvement_pct": improvement,
        "hedged_pnl_mean": float(pnl_series.mean()),
        "hedged_pnl_tstat": t_stat(pnl_series),
        "hedged_pnl_max_dd": max_drawdown(pnl_series),
        "vertical_arb_ok": bool(vertical_ok),
        "calendar_arb_ok": bool(calendar_ok),
        "ssvi_runtime_sec": (t1 - t0),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(metrics, out_dir / "summary.json")
    with open(out_dir / "params.json", "w") as fh:
        json.dump({str(k): vars(v) for k, v in params.items()}, fh, indent=2)
    with open(out_dir / "ssvi_params.json", "w") as fh:
        json.dump({str(k): vars(v) for k, v in ssvi_params.items()}, fh, indent=2)

    # Bucketed diagnostics and capacity output
    bucketed = bucketed_rmse(df, iv_col="iv", iv_fit_col="iv_fit")
    bucketed.to_csv(out_dir / "rmse_buckets.csv", index=False)
    cap.to_csv(out_dir / "capacity.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
