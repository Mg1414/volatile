"""Load option chains and underlying data from parquet files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


@dataclass
class ChainSchema:
    """Column names expected in a standardized option chain dataset."""
    date: str = "date"
    expiry: str = "expiry"
    strike: str = "strike"
    option_type: str = "option_type"
    bid: str = "bid"
    ask: str = "ask"
    volume: str = "volume"
    open_interest: str = "open_interest"


def load_chain(path: Path, schema: Optional[ChainSchema] = None) -> pd.DataFrame:
    """Load chain parquet and validate required columns, returning a DataFrame."""
    schema = schema or ChainSchema()
    df = pd.read_parquet(path)
    cols = [getattr(schema, f) for f in ChainSchema().__dict__.keys() if not f.startswith("__")]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def load_underlying(path: Path) -> pd.DataFrame:
    """Load underlying time series from parquet."""
    return pd.read_parquet(path)
