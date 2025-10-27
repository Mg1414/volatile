"""Toy Heston model pricing and calibration utilities.

Includes a simplified Carr–Madan-style integration for call pricing.
Intended for demos; not production-grade numerical routines.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import least_squares


@dataclass
class HestonParams:
    """Heston parameters: mean reversion (kappa), long-run var (theta),
    vol of vol (sigma), correlation (rho), and initial variance (v0)."""
    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float


def heston_char_func(u: complex, t: float, params: HestonParams) -> complex:
    """Characteristic function of log-price under Heston dynamics."""
    kappa, theta, sigma, rho, v0 = params.kappa, params.theta, params.sigma, params.rho, params.v0
    d = np.sqrt((rho * sigma * 1j * u - kappa) ** 2 + (u ** 2 + 1j * u) * sigma ** 2)
    g = (kappa - rho * sigma * 1j * u - d) / (kappa - rho * sigma * 1j * u + d)
    exp_dt = np.exp(-d * t)
    cf = np.exp(1j * u * (0) + v0 * (1 - exp_dt) / (sigma ** 2 * (1 - g * exp_dt)) * (kappa - rho * sigma * 1j * u - d) + kappa * theta * t)
    return cf


def price_call_heston(s: float, k: float, t: float, r: float, q: float, params: HestonParams) -> float:
    """Carr–Madan integral (simplified) for call option price."""
    N = 200
    du = 0.05
    u = np.arange(1, N + 1) * du
    integrand = np.exp(-1j * u * np.log(k)) * heston_char_func(u - 1j, t, params) / (u * 1j * heston_char_func(-1j, t, params))
    integral = np.trapz(integrand, u)
    price = s * np.exp(-q * t) - np.sqrt(s * k) / np.pi * np.exp(-r * t) * integral.real
    return price


def calibrate_heston(market_prices: np.ndarray, strikes: np.ndarray, tau: float, s: float, r: float, q: float, initial: Tuple[float, float, float, float, float]) -> HestonParams:
    """Least-squares calibration of Heston params to one maturity smile."""
    def residual(theta: np.ndarray) -> np.ndarray:
        params = HestonParams(*theta)
        model = np.array([price_call_heston(s, k, tau, r, q, params) for k in strikes])
        return model - market_prices

    res = least_squares(residual, x0=np.array(initial), bounds=([1e-4, 1e-4, 1e-4, -0.99, 1e-4], [5, 5, 5, 0.99, 5]))
    return HestonParams(*res.x)
