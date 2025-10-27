"""Diagnostic plots for smiles and surface fits."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_smile(df: pd.DataFrame, iv_fit: pd.Series, title: str = "Smile") -> plt.Figure:
    """Scatter market IV vs log-moneyness and overlay a fitted curve."""
    fig, ax = plt.subplots()
    ax.scatter(df["log_moneyness"], df["iv"], label="Market", alpha=0.6)
    ax.plot(df["log_moneyness"], iv_fit, color="red", label="SVI")
    ax.set_xlabel("log-moneyness")
    ax.set_ylabel("IV")
    ax.set_title(title)
    ax.legend()
    return fig
