"""SSVI calibration for single-expiry and full surfaces.

Implements the Gatheral–Jacquier SSVI parameterization with a compact
least-squares calibration routine and basic bounds enforcement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass
class SSVIParams:
    """SSVI parameters for a single expiry.

    theta: total variance level (>0)
    rho: skew parameter (|rho|<1)
    phi: curvature (>0)
    """
    theta: float
    rho: float
    phi: float


def ssvi_total_variance(k: np.ndarray, p: SSVIParams) -> np.ndarray:
    """SSVI (Gatheral–Jacquier) raw surface for a single expiry.

    w(k) = theta/2 * [ 1 + rho * phi * k + sqrt{ (phi*k + rho)**2 + 1 - rho**2 } ]
    """
    theta, rho, phi = p.theta, p.rho, p.phi
    inner = (phi * k + rho) ** 2 + (1 - rho ** 2)
    return 0.5 * theta * (1 + rho * phi * k + np.sqrt(inner))


def _residual(theta_vec: np.ndarray, k: np.ndarray, w_obs: np.ndarray) -> np.ndarray:
    """Residuals for SSVI least-squares with coarse validity checks."""
    theta, rho, phi = theta_vec
    # basic bounds enforcement to discourage invalid regions
    if theta <= 1e-8 or abs(rho) >= 1.0 or phi <= 1e-8:
        return np.ones_like(w_obs) * 1e3
    w_model = ssvi_total_variance(k, SSVIParams(theta, rho, phi))
    return w_model - w_obs


def calibrate_ssvi_expiry(df: pd.DataFrame) -> SSVIParams:
    """Calibrate SSVI parameters for one expiry by least squares."""
    k = df["log_moneyness"].to_numpy()
    t = float(df["tau"].iloc[0])
    w_obs = (df["iv"].to_numpy() ** 2) * t
    init = np.array([np.maximum(w_obs.mean(), 0.05), 0.0, 1.0])
    bounds = ([1e-6, -0.999, 1e-6], [5.0, 0.999, 10.0])
    res = least_squares(_residual, x0=init, bounds=bounds, args=(k, w_obs))
    return SSVIParams(*res.x)


def calibrate_ssvi_surface(df: pd.DataFrame) -> Dict[pd.Timestamp, SSVIParams]:
    """Calibrate SSVI per expiry over the dataset."""
    params: Dict[pd.Timestamp, SSVIParams] = {}
    for expiry, grp in df.groupby("expiry"):
        params[pd.Timestamp(expiry)] = calibrate_ssvi_expiry(grp)
    return params
