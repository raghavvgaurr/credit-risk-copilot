"""Small helpers every feature file uses."""
import numpy as np
import pandas as pd

from credit_copilot.config import RAW_DIR


def read_table(name: str, columns: list[str] | None = None, raw_dir=RAW_DIR) -> pd.DataFrame:
    """Read a CSV and shrink float64 -> float32. My laptop has 8 GB RAM, so this matters."""
    df = pd.read_csv(raw_dir / name, usecols=columns)
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df


def safe_div(a, b):
    """a / b, but NaN instead of inf when b is 0."""
    return np.asarray(a, dtype="float64") / pd.Series(b, dtype="float64").replace(0, np.nan).values


def flatten(agg: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """('DAYS_LATE', 'mean') -> INST_DAYS_LATE_MEAN"""
    agg.columns = [f"{prefix}_{col}_{stat}".upper() for col, stat in agg.columns]
    return agg
