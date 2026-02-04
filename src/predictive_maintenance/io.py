from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_sensor_csv(path: str | Path, timestamp_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values(timestamp_col)
    return df.reset_index(drop=True)


def save_scores(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
