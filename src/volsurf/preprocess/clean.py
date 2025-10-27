"""Preprocessing utilities for option chain data.

Computes mid prices, winsorizes outliers, and infers implied vol using
Black–Scholes with a robust root finder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from scipy.optimize import brentq


@dataclass
class PreprocessConfig:
    """Controls filtering intensity and outlier treatment."""
    min_volume: int = 10
    winsor_quantile: float = 0.005


def mid_price(df: pd.DataFrame, bid_col: str = "bid", ask_col: str = "ask") -> pd.Series:
    """Compute mid price from bid/ask columns."""
    mid = (df[bid_col] + df[ask_col]) / 2.0
    return mid


def winsorize(series: pd.Series, q: float) -> pd.Series:
    """Clip tails at symmetric quantiles to reduce outliers."""
    lower, upper = series.quantile([q, 1 - q])
    return series.clip(lower, upper)


def bs_price(flag: str, s: float, k: float, t: float, r: float, q: float, sigma: float) -> float:
    """Black–Scholes price with continuous carry for C/P flags."""
    from scipy.stats import norm

    if sigma <= 0 or t <= 0:
        return max(0.0, (s * np.exp(-q * t) - k * np.exp(-r * t)) if flag == "C" else (k * np.exp(-r * t) - s * np.exp(-q * t)))
    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if flag == "C":
        return s * np.exp(-q * t) * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    else:
        return k * np.exp(-r * t) * norm.cdf(-d2) - s * np.exp(-q * t) * norm.cdf(-d1)


def implied_vol(row: pd.Series, price_col: str = "mid", flag_col: str = "option_type", s_col: str = "fwd", strike_col: str = "strike", t_col: str = "tau", r_col: str = "rate", q_col: str = "div") -> float:
    """Invert Black–Scholes to recover IV for a single row."""
    price = float(row[price_col])
    if price <= 0:
        return np.nan
    flag = str(row[flag_col]).upper()[0]
    s = float(row[s_col])
    k = float(row[strike_col])
    tau = float(row[t_col])
    if tau <= 0:
        return np.nan
    r = float(row.get(r_col, 0.0))
    q = float(row.get(q_col, 0.0))

    def objective(vol: float) -> float:
        return bs_price(flag, s, k, tau, r, q, vol) - price

    try:
        return brentq(objective, 1e-6, 5.0, maxiter=100)
    except ValueError:
        return np.nan


def prepare_chain(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """Filter, winsorize, compute features and implied vol; drop invalid rows."""
    df = df.copy()
    df = df[df["volume"] >= cfg.min_volume]
    df["mid"] = mid_price(df)
    df["mid"] = winsorize(df["mid"], cfg.winsor_quantile)
    df["log_moneyness"] = np.log(df["strike"] / df["fwd"])
    df["iv"] = df.apply(implied_vol, axis=1)
    df = df.dropna(subset=["iv", "mid", "log_moneyness", "tau"])
    return df
