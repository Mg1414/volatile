"""Static-arbitrage checks for calibrated volatility surfaces."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .svi import SVIParams, svi_total_variance


def vertical_convexity_check(k: np.ndarray, params: SVIParams, tol: float = 1e-6) -> bool:
    """Check non-negativity of second derivative w.r.t. k (vertical convexity)."""
    w = svi_total_variance(k, params)
    second = np.gradient(np.gradient(w, k), k)
    return np.all(second >= -tol)


def calendar_monotonicity_check(k: np.ndarray, params_by_expiry: Dict[pd.Timestamp, SVIParams], taus: Dict[pd.Timestamp, float], tol: float = 1e-6) -> bool:
    """Check IV monotonicity across expiries at fixed k (calendar arbitrage)."""
    expiries = sorted(params_by_expiry.keys())
    for i in range(1, len(expiries)):
        prev, cur = expiries[i - 1], expiries[i]
        w_prev = svi_total_variance(k, params_by_expiry[prev])
        w_cur = svi_total_variance(k, params_by_expiry[cur])
        if np.any(w_cur / taus[cur] < w_prev / taus[prev] - tol):
            return False
    return True
