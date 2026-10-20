"""Load the dataset, build features and split it once, the same way for every script."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common.features import FEATURE_NAMES, build_features
from training.split import time_split

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "creditcard.csv"


@dataclass
class Split:
    X: pd.DataFrame
    y: np.ndarray


def load(path: Path = DATA) -> tuple[Split, Split, Split]:
    """Return (train, valid, test) with features computed causally over the full stream."""
    df = pd.read_csv(path)
    X = build_features(df)
    y = df["Class"].to_numpy()
    parts = time_split(df)
    return tuple(Split(X.loc[idx, FEATURE_NAMES], y[df.index.get_indexer(idx)]) for idx in parts)
