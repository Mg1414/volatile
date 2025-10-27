"""Core performance metrics used in calibration and PnL evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root-mean-square error between arrays."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def t_stat(series: pd.Series) -> float:
    """Simple t-statistic for series mean (no HAC)."""
    return float(series.mean() / (series.std() + 1e-9) * np.sqrt(len(series)))


def max_drawdown(series: pd.Series) -> float:
    """Maximum drawdown of cumulative PnL series."""
    cum = series.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    return float(dd.min())
