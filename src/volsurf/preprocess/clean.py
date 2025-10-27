from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from scipy.optimize import brentq


@dataclass
class PreprocessConfig:
    min_volume: int = 10
    winsor_quantile: float = 0.005


def mid_price(df: pd.DataFrame, bid_col: str = "bid", ask_col: str = "ask") -> pd.Series:
    mid = (df[bid_col] + df[ask_col]) / 2.0
    return mid


def winsorize(series: pd.Series, q: float) -> pd.Series:
    lower, upper = series.quantile([q, 1 - q])
    return series.clip(lower, upper)


def bs_price(flag: str, s: float, k: float, t: float, r: float, q: float, sigma: float) -> float:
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
    df = df.copy()
    df = df[df["volume"] >= cfg.min_volume]
    df["mid"] = mid_price(df)
    df["mid"] = winsorize(df["mid"], cfg.winsor_quantile)
    df["log_moneyness"] = np.log(df["strike"] / df["fwd"])
    df["iv"] = df.apply(implied_vol, axis=1)
    df = df.dropna(subset=["iv", "mid", "log_moneyness", "tau"])
    return df

