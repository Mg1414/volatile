from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float


@dataclass
class SVIConfig:
    penalty_vertical: float = 1000.0
    penalty_calendar: float = 500.0
    loss_weight: float = 1.0


def svi_total_variance(k: np.ndarray, params: SVIParams) -> np.ndarray:
    a, b, rho, m, sigma = params.a, params.b, params.rho, params.m, params.sigma
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def cost_function(theta: np.ndarray, k: np.ndarray, w_obs: np.ndarray, cfg: SVIConfig) -> np.ndarray:
    a, b, rho, m, sigma = theta
    if b <= 0 or sigma <= 0 or abs(rho) >= 1:
        return np.ones_like(w_obs) * 1e3
    params = SVIParams(a, b, rho, m, sigma)
    w_model = svi_total_variance(k, params)
    residuals = (w_model - w_obs) * cfg.loss_weight
    # Vertical convexity penalty: second derivative must be >=0
    second = b * sigma ** 2 / ((k - m) ** 2 + sigma ** 2) ** 1.5
    penalty_vert = np.clip(-second, 0, None) * cfg.penalty_vertical
    return residuals + penalty_vert


def calibrate_expiry(df: pd.DataFrame, initial: Tuple[float, float, float, float, float], cfg: SVIConfig) -> SVIParams:
    k = df["log_moneyness"].to_numpy()
    t = df["tau"].iloc[0]
    w_obs = (df["iv"].to_numpy() ** 2) * t
    res = least_squares(cost_function, x0=np.array(initial), args=(k, w_obs, cfg), bounds=([-1, 1e-6, -0.999, -5, 1e-6], [5, 5, 0.999, 5, 5]))
    return SVIParams(*res.x)


def calibrate_surface(df: pd.DataFrame, cfg: SVIConfig) -> Dict[pd.Timestamp, SVIParams]:
    params = {}
    prev = (0.1, 0.2, 0.0, 0.0, 0.3)
    for expiry, grp in df.groupby("expiry"):
        p = calibrate_expiry(grp, prev, cfg)
        params[pd.Timestamp(expiry)] = p
        prev = (p.a, p.b, p.rho, p.m, p.sigma)
    return params

