"""PnL and capacity utilities for hedging and execution demos."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class HedgingConfig:
    """Parameters controlling hedging frequency and cost model."""
    iv_threshold: float = 0.02
    hedge_frequency: int = 1  # days
    borrow_rate: float = 0.02
    fee_bps: float = 0.5


def delta(flag: str, s: float, k: float, t: float, r: float, q: float, sigma: float) -> float:
    """Black–Scholes delta for call/put with continuous carry."""
    from scipy.stats import norm

    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * sqrt_t)
    if flag == "C":
        return np.exp(-q * t) * norm.cdf(d1)
    return -np.exp(-q * t) * norm.cdf(-d1)


def hedged_pnl(trades: pd.DataFrame, cfg: HedgingConfig) -> pd.Series:
    """Toy delta-hedged mispricing PnL proxy.

    Goes long the mispriced side when |iv_mkt - iv_fit| exceeds threshold,
    delta-hedges with underlying, and accumulates cash minus costs.
    """
    pnl = []
    cash = 0.0
    position = 0.0
    for _, row in trades.iterrows():
        flag = row["option_type"]
        s = row["fwd"]
        k = row["strike"]
        t = row["tau"]
        iv_mkt = row["iv"]
        iv_fit = row["iv_fit"]
        if abs(iv_mkt - iv_fit) < cfg.iv_threshold:
            pnl.append(0.0)
            continue
        qty = np.sign(iv_mkt - iv_fit)
        sigma = iv_fit
        d = delta(flag, s, k, t, row.get("rate", 0.0), row.get("div", 0.0), sigma)
        option_pnl = qty * (iv_mkt - iv_fit) * 100  # proxy for theta/vega gains
        hedge_cost = -qty * d * s
        cost = cfg.fee_bps * 1e-4 * abs(hedge_cost)
        cash += option_pnl + hedge_cost - cost
        position += qty
        pnl.append(cash - cfg.borrow_rate * abs(position))
    return pd.Series(pnl, index=trades.index, name="hedged_pnl")


def capacity_curve(spread: pd.Series, signal: pd.Series, fees_bps: float = 0.5,
                   parts: list[float] | None = None) -> pd.DataFrame:
    """Estimate net pnl vs participation rates (simple affine model).

    net ≈ signal_edge - (fees + slippage), with slippage ~ spread * participation.
    Returns a DataFrame with columns: participation, net_bps.
    """
    if parts is None:
        parts = [0.01, 0.02, 0.05, 0.1, 0.2]
    spread = spread.astype(float)
    signal = signal.astype(float)
    out = []
    avg_spread = float(spread.mean())
    edge_bps = float((signal.mean()) * 1e4)
    for p in parts:
        slippage_bps = avg_spread * p * 1e4
        net_bps = edge_bps - (fees_bps + slippage_bps)
        out.append({"participation": p, "net_bps": net_bps})
    return pd.DataFrame(out)
