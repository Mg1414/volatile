"""Validation helpers: bucketed error summaries and leakage checks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bucketed_rmse(df: pd.DataFrame, iv_col: str = "iv", iv_fit_col: str = "iv_fit",
                  k_col: str = "log_moneyness", t_col: str = "tau",
                  k_bins: int = 5, t_bins: int = 4) -> pd.DataFrame:
    """Compute RMSE per (log-moneyness, tenor) quantile bucket pair."""
    df = df.copy()
    df["k_bin"] = pd.qcut(df[k_col], q=k_bins, duplicates="drop")
    df["t_bin"] = pd.qcut(df[t_col], q=t_bins, duplicates="drop")
    grp = df.groupby(["t_bin", "k_bin"])
    rmse = np.sqrt(((grp[iv_col].mean() - grp[iv_fit_col].mean()) ** 2))
    return rmse.rename("rmse").reset_index()


def validate_no_leakage(df: pd.DataFrame) -> bool:
    """Basic leakage checks: non-negative tenors and monotone dates per expiry."""
    ok_tau = (df["tau"] >= 0).all()
    # if date present, ensure increasing within each expiry
    ok_order = True
    if "date" in df.columns:
        for _, g in df.groupby("expiry"):
            if not g["date"].is_monotonic_increasing:
                ok_order = False
                break
    return bool(ok_tau and ok_order)
