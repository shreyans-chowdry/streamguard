"""Time-based train / validation / test split (70 / 15 / 15 of transactions in Time order).

Fraud patterns drift and production always predicts the future from the past,
so a random split would leak later transactions into training and overstate
performance. Cut points are moved forward to the next new timestamp, so all
transactions in the same second land in the same split.

Stream features are computed on the full stream before splitting. That is not
leakage here: every feature uses only transactions that arrived earlier, and
the live stream likewise carries state from the training period into the test
period.
"""

from __future__ import annotations

import pandas as pd

FRACTIONS = (0.70, 0.15, 0.15)


def time_split(df: pd.DataFrame, fractions: tuple[float, float, float] = FRACTIONS):
    """Return (train, valid, test) index arrays, ordered by Time."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    order = df.sort_values("Time", kind="stable").index.to_numpy()
    times = df.loc[order, "Time"].to_numpy()
    n = len(order)

    def cut(k: int) -> int:
        while 0 < k < n and times[k] == times[k - 1]:
            k += 1
        return k

    a = cut(int(round(n * fractions[0])))
    b = cut(int(round(n * (fractions[0] + fractions[1]))))
    return order[:a], order[a:b], order[b:]


def describe(df: pd.DataFrame, parts) -> pd.DataFrame:
    """Rows, frauds, fraud rate and time range of each split (for logging)."""
    rows = []
    for name, idx in zip(("train", "valid", "test"), parts, strict=True):
        part = df.loc[idx]
        rows.append({
            "split": name,
            "rows": len(part),
            "frauds": int(part["Class"].sum()),
            "fraud_rate_pct": round(100 * part["Class"].mean(), 4),
            "time_from_h": round(part["Time"].min() / 3600, 2),
            "time_to_h": round(part["Time"].max() / 3600, 2),
        })
    return pd.DataFrame(rows)

